#!/usr/bin/env python3
"""Export native head_dim=128 Qwen3-0.6B-Bidir `.pt` -> `.rflxq8` v2 (`RFLXQ8V2`).

Preserves ALL native Qwen3-0.6B weights with ZERO head_dim folding:
  - native head_dim=128 (q_proj=[2048,1024], k/v=[1024,1024], o_proj=[1024,2048])
  - per-layer input_layernorm, q_norm, k_norm, post_attention_layernorm (f32)
  - final encoder.norm (f32)
  - exact listwise_head [49, 1024] + bias, copy_span_head + bias, hazard_head + bias
  - Q8_0 32x4 pre-packed SME2 panels matching android/app/src/main/cpp/reflex_decision_scorer.cpp

`--dry-run` validates layout math with stdlib only (no torch/numpy).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

MAGIC_V2 = b"RFLXQ8V2"
HEADER_STRUCT = struct.Struct("<8s12I2f4fIIQ")
assert HEADER_STRUCT.size == 96


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def packed_bytes(out_f: int, in_f: int) -> int:
    return ceil_div(out_f, 32) * ceil_div(in_f, 4) * 128


def expected_v2_payload_bytes(
    *, layers: int, d: int, d_ff: int, heads: int, kv_heads: int,
    head_dim: int, vocab_size: int, k_cands: int = 48, num_hazards: int = 4,
) -> int:
    qdim = heads * head_dim
    kvdim = kv_heads * head_dim
    qkv = qdim + 2 * kvdim
    total = vocab_size * d + vocab_size * 4
    def add(o: int, i: int) -> int:
        return packed_bytes(o, i) + o * 4
    for _ in range(layers):
        total += d * 4  # input_layernorm
        total += add(qkv, d)
        total += head_dim * 4 * 2  # q_norm + k_norm
        total += add(d, qdim)
        total += d * 4  # post_attention_layernorm
        total += add(d_ff, d) + add(d_ff, d) + add(d, d_ff)
    total += d * 4  # final_norm
    total += add(k_cands + 1, d) + (k_cands + 1) * 4
    total += add(2, d) + 2 * 4
    total += add(num_hazards, d) + num_hazards * 4
    return total


def export_pt_to_rflxq8_v2(
    pt_path: Path,
    out_path: Path,
    *,
    temperature: float = 2.0,
    conformal_q: float = 0.8884,
    lineage_origin: int = 0xFF,
) -> dict[str, object]:
    import numpy as np
    import torch

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt

    emb = sd["encoder.embed_tokens.weight"].float().numpy()  # [V, d]
    vocab_size, d = emb.shape
    layers = sum(1 for k in sd if k.endswith(".self_attn.q_proj.weight"))
    q0 = sd["encoder.layers.0.self_attn.q_proj.weight"]
    k0 = sd["encoder.layers.0.self_attn.k_proj.weight"]
    qn0 = sd["encoder.layers.0.self_attn.q_norm.weight"]
    up0 = sd["encoder.layers.0.mlp.up_proj.weight"]
    lw0 = sd["listwise_head.weight"]

    head_dim = int(qn0.shape[0])
    heads = int(q0.shape[0]) // head_dim
    kv_heads = int(k0.shape[0]) // head_dim
    d_ff = int(up0.shape[0])
    k_cands = int(lw0.shape[0]) - 1

    def quant_pack_32x4(mat_f32: np.ndarray) -> bytes:
        # mat_f32: [N, K]
        n, k = mat_f32.shape
        amax = np.max(np.abs(mat_f32), axis=1)
        scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(mat_f32 / scales[:, None]), -127, 127).astype(np.int8)
        n_tiles = ceil_div(n, 32)
        k_steps = ceil_div(k, 4)
        padded = np.zeros((n_tiles * 32, k_steps * 4), dtype=np.int8)
        padded[:n, :k] = q
        # Vectorized reshape into [n_tiles, k_steps, 2(half), 16(col), 4(krem)]
        p = padded.reshape(n_tiles, 2, 16, k_steps, 4).transpose(0, 3, 1, 2, 4)
        return p.tobytes() + scales.tobytes()

    payload_bytes = expected_v2_payload_bytes(
        layers=layers, d=d, d_ff=d_ff, heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, vocab_size=vocab_size, k_cands=k_cands, num_hazards=4,
    )
    header = HEADER_STRUCT.pack(
        MAGIC_V2, 2, layers, d, d_ff, heads, kv_heads, vocab_size,
        512, k_cands, 7, 4, lineage_origin,
        float(temperature), float(conformal_q),
        0.5, 0.5, 0.5, 0.5,
        96, head_dim, payload_bytes,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    written = 0
    with os.fdopen(fd, "wb") as fh:
        fh.write(header)
        # Embeddings: row-major int8 + f32 scales
        emb_amax = np.max(np.abs(emb), axis=1)
        emb_scales = np.where(emb_amax > 0.0, emb_amax / 127.0, 1.0).astype(np.float32)
        emb_q = np.clip(np.rint(emb / emb_scales[:, None]), -127, 127).astype(np.int8)
        fh.write(emb_q.tobytes()); written += emb_q.nbytes
        fh.write(emb_scales.tobytes()); written += emb_scales.nbytes

        for l in range(layers):
            pfx = f"encoder.layers.{l}"
            in_ln = sd[f"{pfx}.input_layernorm.weight"].float().numpy().astype(np.float32)
            fh.write(in_ln.tobytes()); written += in_ln.nbytes

            q_w = sd[f"{pfx}.self_attn.q_proj.weight"].float().numpy()
            k_w = sd[f"{pfx}.self_attn.k_proj.weight"].float().numpy()
            v_w = sd[f"{pfx}.self_attn.v_proj.weight"].float().numpy()
            qkv_w = np.concatenate([q_w, k_w, v_w], axis=0)
            b = quant_pack_32x4(qkv_w); fh.write(b); written += len(b)

            qn = sd[f"{pfx}.self_attn.q_norm.weight"].float().numpy().astype(np.float32)
            kn = sd[f"{pfx}.self_attn.k_norm.weight"].float().numpy().astype(np.float32)
            fh.write(qn.tobytes()); written += qn.nbytes
            fh.write(kn.tobytes()); written += kn.nbytes

            o_w = sd[f"{pfx}.self_attn.o_proj.weight"].float().numpy()
            b = quant_pack_32x4(o_w); fh.write(b); written += len(b)

            post_ln = sd[f"{pfx}.post_attention_layernorm.weight"].float().numpy().astype(np.float32)
            fh.write(post_ln.tobytes()); written += post_ln.nbytes

            up_w = sd[f"{pfx}.mlp.up_proj.weight"].float().numpy()
            gate_w = sd[f"{pfx}.mlp.gate_proj.weight"].float().numpy()
            down_w = sd[f"{pfx}.mlp.down_proj.weight"].float().numpy()
            for w in (up_w, gate_w, down_w):
                b = quant_pack_32x4(w); fh.write(b); written += len(b)

        fn = sd["encoder.norm.weight"].float().numpy().astype(np.float32)
        fh.write(fn.tobytes()); written += fn.nbytes

        for hname in ("listwise_head", "copy_span_head", "hazard_head"):
            hw = sd[f"{hname}.weight"].float().numpy()
            hb = sd[f"{hname}.bias"].float().numpy().astype(np.float32)
            b = quant_pack_32x4(hw); fh.write(b); written += len(b)
            fh.write(hb.tobytes()); written += hb.nbytes

    assert written == payload_bytes, f"written {written} != expected {payload_bytes}"
    os.chmod(out_path, 0o600)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "ok": True,
        "format": "RFLXQ8V2",
        "layers": layers, "d": d, "d_ff": d_ff,
        "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
        "vocab_size": vocab_size, "K": k_cands,
        "bytes": 96 + written, "sha256": sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pt", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--conformal-q", type=float, default=0.8884)
    args = ap.parse_args()
    if args.dry_run:
        pb = expected_v2_payload_bytes(
            layers=28, d=1024, d_ff=3072, heads=16, kv_heads=8, head_dim=128, vocab_size=151936,
        )
        print(json.dumps({"ok": True, "dry_run": True, "format": "RFLXQ8V2", "expected_bytes": 96 + pb}))
        return
    if not args.pt or not args.out:
        raise SystemExit("--pt and --out required")
    res = export_pt_to_rflxq8_v2(
        args.pt, args.out, temperature=args.temperature, conformal_q=args.conformal_q,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
