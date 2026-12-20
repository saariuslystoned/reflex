from __future__ import annotations

import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_qwen3_rflxq8_v2 as exp  # noqa: E402


def _quant_pack_32x4_py(mat: list[list[float]]) -> tuple[bytes, list[float], list[list[float]]]:
    n = len(mat)
    k = len(mat[0])
    scales: list[float] = []
    qmat: list[list[int]] = []
    deq: list[list[float]] = []
    for row in mat:
        amax = max((abs(v) for v in row), default=0.0)
        sc = (amax / 127.0) if amax > 0.0 else 1.0
        scales.append(sc)
        qrow = [max(-127, min(127, int(round(v / sc)))) for v in row]
        qmat.append(qrow)
        deq.append([qv * sc for qv in qrow])

    n_tiles = exp.ceil_div(n, 32)
    k_steps = exp.ceil_div(k, 4)
    buf = bytearray(n_tiles * k_steps * 128)
    for nt in range(n_tiles):
        for ks in range(k_steps):
            base = (nt * k_steps + ks) * 128
            for half in range(2):
                for col in range(16):
                    row_idx = nt * 32 + half * 16 + col
                    for kr in range(4):
                        col_idx = ks * 4 + kr
                        val = qmat[row_idx][col_idx] if (row_idx < n and col_idx < k) else 0
                        buf[base + half * 64 + col * 4 + kr] = val & 0xFF
    out = bytes(buf) + struct.pack(f"<{n}f", *scales)
    return out, scales, deq


def _rmsnorm(vec: list[float], weight: list[float], eps: float = 1e-6) -> list[float]:
    ss = sum(v * v for v in vec) / len(vec)
    inv = 1.0 / math.sqrt(ss + eps)
    return [v * inv * w for v, w in zip(vec, weight)]


def _rope_neox(vec: list[float], pos: int, theta: float = 1_000_000.0) -> list[float]:
    hd = len(vec)
    half = hd // 2
    out = list(vec)
    for i in range(half):
        freq = 1.0 / (theta ** (2.0 * i / hd))
        ang = pos * freq
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = vec[i], vec[i + half]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def _matvec(mat: list[list[float]], x: list[float]) -> list[float]:
    return [sum(w * xi for w, xi in zip(row, x)) for row in mat]


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


class TestRflxQ8V2Parity(unittest.TestCase):
    def test_dry_run_qwen3_06b_exact_byte_layout(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "export_qwen3_rflxq8_v2.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout)
        self.assertTrue(info["ok"])
        self.assertEqual(info["format"], "RFLXQ8V2")
        self.assertEqual(info["expected_bytes"], 598_362_136)

    def test_synthetic_v2_cpp_vs_fp32_reference_parity(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        if cxx is None:
            self.skipTest("no C++17 host compiler available")

        rng = random.Random(20261130)
        layers, d, d_ff = 2, 32, 64
        heads, kv_heads, head_dim = 4, 2, 8
        vocab, k_cands, num_hazards = 64, 4, 4
        qdim = heads * head_dim
        kvdim = kv_heads * head_dim
        qkv_dim = qdim + 2 * kvdim

        def rand_mat(r: int, c: int, scale: float = 0.25) -> list[list[float]]:
            return [[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)]

        def rand_vec(n: int, lo: float = 0.8, hi: float = 1.2) -> list[float]:
            return [rng.uniform(lo, hi) for _ in range(n)]

        emb_f = rand_mat(vocab, d, 0.5)
        emb_scales: list[float] = []
        emb_q = bytearray()
        emb_deq: list[list[float]] = []
        for row in emb_f:
            amax = max(abs(v) for v in row)
            sc = amax / 127.0 if amax > 0 else 1.0
            emb_scales.append(sc)
            qrow = [max(-127, min(127, int(round(v / sc)))) for v in row]
            emb_q.extend((qv & 0xFF) for qv in qrow)
            emb_deq.append([qv * sc for qv in qrow])

        payload = bytearray()
        payload.extend(emb_q)
        payload.extend(struct.pack(f"<{vocab}f", *emb_scales))

        layer_weights = []
        for _ in range(layers):
            in_ln = rand_vec(d)
            qkv_m = rand_mat(qkv_dim, d)
            q_norm = rand_vec(head_dim)
            k_norm = rand_vec(head_dim)
            o_m = rand_mat(d, qdim)
            post_ln = rand_vec(d)
            gate_m = rand_mat(d_ff, d)
            up_m = rand_mat(d_ff, d)
            down_m = rand_mat(d, d_ff)

            qkv_b, _, qkv_deq = _quant_pack_32x4_py(qkv_m)
            o_b, _, o_deq = _quant_pack_32x4_py(o_m)
            gate_b, _, gate_deq = _quant_pack_32x4_py(gate_m)
            up_b, _, up_deq = _quant_pack_32x4_py(up_m)
            down_b, _, down_deq = _quant_pack_32x4_py(down_m)

            payload.extend(struct.pack(f"<{d}f", *in_ln))
            payload.extend(qkv_b)
            payload.extend(struct.pack(f"<{head_dim}f", *q_norm))
            payload.extend(struct.pack(f"<{head_dim}f", *k_norm))
            payload.extend(o_b)
            payload.extend(struct.pack(f"<{d}f", *post_ln))
            payload.extend(up_b)
            payload.extend(gate_b)
            payload.extend(down_b)

            layer_weights.append({
                "in_ln": in_ln, "qkv": qkv_deq, "q_norm": q_norm, "k_norm": k_norm,
                "o": o_deq, "post_ln": post_ln, "gate": gate_deq, "up": up_deq, "down": down_deq,
            })

        final_norm = rand_vec(d)
        lw_m = rand_mat(k_cands + 1, d, 0.5)
        lw_bias = rand_vec(k_cands + 1, -0.4, 0.4)
        cp_m = rand_mat(2, d, 0.3)
        cp_bias = rand_vec(2, -0.2, 0.2)
        hz_m = rand_mat(num_hazards, d, 0.5)
        hz_bias = rand_vec(num_hazards, -0.5, 0.5)

        lw_b, _, lw_deq = _quant_pack_32x4_py(lw_m)
        cp_b, _, _ = _quant_pack_32x4_py(cp_m)
        hz_b, _, hz_deq = _quant_pack_32x4_py(hz_m)

        payload.extend(struct.pack(f"<{d}f", *final_norm))
        payload.extend(lw_b)
        payload.extend(struct.pack(f"<{k_cands + 1}f", *lw_bias))
        payload.extend(cp_b)
        payload.extend(struct.pack("<2f", *cp_bias))
        payload.extend(hz_b)
        payload.extend(struct.pack(f"<{num_hazards}f", *hz_bias))

        expected = exp.expected_v2_payload_bytes(
            layers=layers, d=d, d_ff=d_ff, heads=heads, kv_heads=kv_heads,
            head_dim=head_dim, vocab_size=vocab, k_cands=k_cands, num_hazards=num_hazards,
        )
        self.assertEqual(len(payload), expected)

        header = exp.HEADER_STRUCT.pack(
            exp.MAGIC_V2, 2, layers, d, d_ff, heads, kv_heads, vocab,
            64, k_cands, 7, num_hazards, 0xFF,
            2.0, 0.85,
            0.5, 0.5, 0.5, 0.5,
            96, head_dim, len(payload),
        )

        def py_forward(toks: list[int], n_cand: int) -> tuple[list[float], list[float]]:
            h = [list(emb_deq[t]) for t in toks]
            seq_len = len(toks)
            scale = 1.0 / math.sqrt(head_dim)
            gqa = heads // kv_heads
            for lw in layer_weights:
                normed = [_rmsnorm(row, lw["in_ln"]) for row in h]
                qkv = [_matvec(lw["qkv"], row) for row in normed]
                qs = []
                ks = []
                vs = []
                for pos in range(seq_len):
                    q_row = qkv[pos][:qdim]
                    k_row = qkv[pos][qdim:qdim + kvdim]
                    v_row = qkv[pos][qdim + kvdim:]
                    qh = [_rope_neox(_rmsnorm(q_row[hi * head_dim:(hi + 1) * head_dim], lw["q_norm"]), pos)
                          for hi in range(heads)]
                    kh = [_rope_neox(_rmsnorm(k_row[ki * head_dim:(ki + 1) * head_dim], lw["k_norm"]), pos)
                          for ki in range(kv_heads)]
                    vh = [v_row[ki * head_dim:(ki + 1) * head_dim] for ki in range(kv_heads)]
                    qs.append(qh)
                    ks.append(kh)
                    vs.append(vh)

                ctx_all = []
                for i in range(seq_len):
                    flat = []
                    for hi in range(heads):
                        ki = hi // gqa
                        scores = [
                            sum(a * b for a, b in zip(qs[i][hi], ks[j][ki])) * scale
                            for j in range(seq_len)
                        ]
                        mx = max(scores)
                        ex = [math.exp(s - mx) for s in scores]
                        sm = sum(ex)
                        probs = [e / sm for e in ex]
                        out_h = [0.0] * head_dim
                        for j in range(seq_len):
                            p = probs[j]
                            for u in range(head_dim):
                                out_h[u] += p * vs[j][ki][u]
                        flat.extend(out_h)
                    ctx_all.append(flat)

                o_out = [_matvec(lw["o"], row) for row in ctx_all]
                h = [[a + b for a, b in zip(hr, orow)] for hr, orow in zip(h, o_out)]

                normed2 = [_rmsnorm(row, lw["post_ln"]) for row in h]
                mlp_out = []
                for row in normed2:
                    g = _matvec(lw["gate"], row)
                    u = _matvec(lw["up"], row)
                    act = [_silu(gv) * uv for gv, uv in zip(g, u)]
                    mlp_out.append(_matvec(lw["down"], act))
                h = [[a + b for a, b in zip(hr, mr)] for hr, mr in zip(h, mlp_out)]

            h = [_rmsnorm(row, final_norm) for row in h]
            pooled = [sum(h[t][j] for t in range(seq_len)) / seq_len for j in range(d)]
            raw_lw = [v + b for v, b in zip(_matvec(lw_deq, pooled), lw_bias)]
            raw_hz = [v + b for v, b in zip(_matvec(hz_deq, pooled), hz_bias)]
            hz_probs = [1.0 / (1.0 + math.exp(-x)) for x in raw_hz]
            return raw_lw[:n_cand] + [raw_lw[k_cands]], hz_probs

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_path = tmp_path / "tiny_v2.rflxq8"
            model_path.write_bytes(header + payload)
            bin_path = tmp_path / "reflex_v2_parity_cli"
            subprocess.run(
                [
                    cxx, "-std=c++17", "-O2",
                    f"-I{REPO_ROOT / 'native'}",
                    str(REPO_ROOT / "native" / "reflex_v2_parity_cli.cpp"),
                    str(REPO_ROOT / "native" / "reflex_decision_scorer.cpp"),
                    "-o", str(bin_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            test_cases = [
                (4, [1, 5, 9, 13, 21]),
                (3, [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]),
                (4, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 1]),
                (2, [(i * 7 + 3) % vocab for i in range(33)]),
            ]
            stdin_lines = [f"{nc} " + " ".join(str(t) for t in toks) for nc, toks in test_cases]
            proc = subprocess.run(
                [str(bin_path), str(model_path)],
                input="\n".join(stdin_lines) + "\n",
                capture_output=True,
                text=True,
                check=True,
            )
            cpp_rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual(len(cpp_rows), len(test_cases))

            for (nc, toks), cpp_d in zip(test_cases, cpp_rows):
                py_logits, py_hz = py_forward(toks, nc)
                cpp_logits = [float(x) for x in cpp_d["raw_logits"]]
                self.assertEqual(len(py_logits), len(cpp_logits))
                dot = sum(a * b for a, b in zip(py_logits, cpp_logits))
                na = math.sqrt(sum(a * a for a in py_logits))
                nb = math.sqrt(sum(b * b for b in cpp_logits))
                cos = dot / max(1e-12, na * nb)
                self.assertGreaterEqual(cos, 0.999, f"cos={cos} py={py_logits} cpp={cpp_logits}")
                py_top = max(range(len(py_logits)), key=lambda i: py_logits[i])
                cpp_top = max(range(len(cpp_logits)), key=lambda i: cpp_logits[i])
                self.assertEqual(py_top, cpp_top)
                for ph, ch in zip(py_hz, cpp_d["hazard_probs"]):
                    self.assertAlmostEqual(ph, float(ch), delta=0.02)


if __name__ == "__main__":
    unittest.main()
