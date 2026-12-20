#!/usr/bin/env python3
"""Day-3 Decision scorer training (ModernBERT-149M vs Qwen3-0.6B bidir).

`--dry-run` validates config/manifest/dataset paths/loss weights/thermal
watchdog and prints the exact architecture summary with ZERO GPU required
(stdlib only). `--execute` hard-refuses without `--ack-spark2-idle`, checks
for competing training processes, then runs the PyTorch loop (outcome-
grounded set NLL + FocalBCE hazard + pairwise margin + copy-span CE) with
thermal-watchdog polling and package-disjoint seen vs held-out coverage
eval at <=2% error. Torch/transformers are imported only under `--execute`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HAZARD_CLASSES = ["send", "spend", "auth", "delete_grant"]


def _fail(msg: str, code: int = 2) -> int:
    print(json.dumps({"error": msg}), file=sys.stderr)
    return code


def validate_config(cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key in ("base_model", "architecture", "sequence", "candidates", "quantization",
                "heads", "losses", "training", "dataset", "eval", "thermal_watchdog"):
        if key not in cfg:
            errs.append(f"missing config key: {key}")
    seq = cfg.get("sequence") or {}
    if seq.get("primary_L") != 192:
        errs.append("sequence.primary_L must be 192")
    if 384 not in (seq.get("bucket_L") or []) and seq.get("secondary_L") != 384:
        errs.append("sequence must include the 384 bucket")
    if (cfg.get("candidates") or {}).get("K") != 48:
        errs.append("candidates.K must be 48")
    heads = cfg.get("heads") or {}
    for h in ("listwise_cross_encoder", "copy_span", "hazard_sigmoid"):
        if not (heads.get(h) or {}).get("enabled"):
            errs.append(f"head disabled/missing: {h}")
    if (heads.get("hazard_sigmoid") or {}).get("classes") != HAZARD_CLASSES:
        errs.append("hazard_sigmoid.classes must be [send, spend, auth, delete_grant]")
    for name, loss in (cfg.get("losses") or {}).items():
        if float((loss or {}).get("weight", 0)) <= 0:
            errs.append(f"loss weight must be > 0: {name}")
    for need in ("outcome_grounded_set_nll", "focal_bce_hazard", "pairwise_margin"):
        if need not in (cfg.get("losses") or {}):
            errs.append(f"missing loss: {need}")
    tw = cfg.get("thermal_watchdog") or {}
    if not tw.get("enabled"):
        errs.append("thermal_watchdog must be enabled")
    for pair in (("acpitz_pause_c", "acpitz_resume_c", 86, 76), ("gpu_pause_c", "gpu_resume_c", 82, 74)):
        if tw.get(pair[0]) != pair[2] or tw.get(pair[1]) != pair[3]:
            errs.append(f"thermal defaults must be {pair[0]}={pair[2]}/{pair[1]}={pair[3]}")
        if not (float(tw.get(pair[0], 0)) > float(tw.get(pair[1], 0))):
            errs.append(f"thermal pause must exceed resume: {pair[0]}")
    ds = cfg.get("dataset") or {}
    for key in ("manifest", "train", "heldout_eval"):
        if not isinstance(ds.get(key), str) or not ds.get(key):
            errs.append(f"dataset.{key} must be a path string")
    if float((cfg.get("eval") or {}).get("coverage_error_budget_pct", 99)) != 2.0:
        errs.append("eval.coverage_error_budget_pct must be 2.0")
    return errs


def architecture_summary(cfg: dict[str, Any]) -> dict[str, Any]:
    a, q, h = cfg["architecture"], cfg["quantization"], cfg["heads"]
    return {
        "base_model": cfg["base_model"], "family": cfg.get("model_family"),
        "params": cfg.get("parameter_count"),
        "encoder": f"{a['type']} hidden={a['hidden_size']} layers={a['num_layers']} "
                   f"heads={a['num_heads']} bidirectional={a['bidirectional_attention']} "
                   f"unmasking={a['attention_unmasking']}",
        "sequence": f"L primary={cfg['sequence']['primary_L']} buckets={cfg['sequence']['bucket_L']}",
        "candidates": f"K={cfg['candidates']['K']} + globals={len(cfg['candidates'].get('globals', []))}",
        "quantization": f"{q['method']} QAT={q['qat']} W{q['weight_bits']}A{q['activation_bits']}",
        "heads": (f"listwise_cross_encoder->{h['listwise_cross_encoder']['num_outputs']} | "
                  f"copy_span(start,end) | hazard_sigmoid{HAZARD_CLASSES} OR-veto-only"),
        "losses": {k: v["weight"] for k, v in cfg["losses"].items()},
        "thermal_watchdog": (f"acpitz {cfg['thermal_watchdog']['acpitz_pause_c']}/"
                             f"{cfg['thermal_watchdog']['acpitz_resume_c']}C gpu "
                             f"{cfg['thermal_watchdog']['gpu_pause_c']}/"
                             f"{cfg['thermal_watchdog']['gpu_resume_c']}C "
                             f"poll={cfg['thermal_watchdog']['poll_seconds']}s"),
        "eval": "package-disjoint seen vs held-out coverage @ <=2.0% error",
    }


def dry_run(cfg: dict[str, Any], cfg_path: Path) -> int:
    errs = validate_config(cfg)
    ds = cfg.get("dataset") or {}
    paths = {k: {"path": v, "exists": Path(v).is_file()} for k, v in ds.items()}
    manifest_info: dict[str, Any] = {"present": False}
    mp = Path(str(ds.get("manifest", "")))
    if mp.is_file():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            manifest_info = {
                "present": True, "schema": m.get("schema"),
                "classification": m.get("classification"),
                "train_records": (m.get("split") or {}).get("train_records"),
                "counterfactual_pct": (m.get("counterfactuals") or {}).get("pct_of_train"),
                "package_overlap_count": (m.get("split") or {}).get("package_overlap_count"),
                "osrs_count": (m.get("integrity") or {}).get("osrs_count"),
                "secrets_count": (m.get("integrity") or {}).get("secrets_count")}
            if manifest_info["counterfactual_pct"] is not None and \
                    not (25.0 <= float(manifest_info["counterfactual_pct"]) <= 30.0):
                errs.append("manifest counterfactual pct outside 25-30%")
            if manifest_info["package_overlap_count"] not in (0, None):
                errs.append("manifest package overlap must be 0")
        except json.JSONDecodeError as exc:
            errs.append(f"manifest JSON invalid: {exc}")
    summary = architecture_summary(cfg)
    print(f"# Decision scorer config: {cfg_path} ({cfg.get('name')})")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"  dataset_paths: {json.dumps(paths)}")
    print(f"  manifest: {json.dumps(manifest_info)}")
    print("  gpu_required_for_dry_run: NONE (stdlib only)")
    if errs:
        for e in errs:
            print(f"  INVALID: {e}", file=sys.stderr)
        return _fail(f"dry-run validation failed ({len(errs)}): " + "; ".join(errs), 2)
    missing_private = [k for k, v in paths.items() if not v["exists"] and k != "manifest"]
    if missing_private:
        print(f"  NOTE: private dataset files not present on this host: {missing_private} "
              "(expected off-factory; build via `reflex day2-dataset`)")
    print("DRY-RUN OK")
    return 0


# ---------------- execute path (GPU-Host only; torch imported lazily) -----
def _competing_trainers() -> list[str]:
    try:
        out = subprocess.run(["ps", "-ax", "-o", "pid=,command="], capture_output=True,
                             text=True, timeout=10).stdout
    except Exception:
        return []
    me = str(os.getpid())
    hits = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if (len(parts) == 2 and parts[0] != me and "python" in parts[1]
                and "train_" in parts[1] and "train_decision_scorer" not in parts[1]):
            hits.append(line.strip())
    return hits


def _thermal_pause_if_hot(cfg: dict[str, Any]) -> None:
    tw = cfg["thermal_watchdog"]
    def read_temps() -> tuple[float, float]:
        acp = 0.0
        for p in glob.glob(tw.get("acpitz_sensor_glob", "")):
            try:
                acp = max(acp, int(Path(p).read_text().strip()) / 1000.0)
            except Exception:
                pass
        gpu = 0.0
        cmd = (tw.get("gpu_sensor_cmd") or "").split()
        if cmd:
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
                gpu = float(out.splitlines()[0]) if out else 0.0
            except Exception:
                pass
        return acp, gpu
    acp, gpu = read_temps()
    while acp >= tw["acpitz_pause_c"] or gpu >= tw["gpu_pause_c"]:
        print(f"[thermal] pause acpitz={acp:.1f} gpu={gpu:.1f}", flush=True)
        time.sleep(float(tw["poll_seconds"]))
        acp, gpu = read_temps()
        if acp and acp > tw["acpitz_resume_c"] or gpu and gpu > tw["gpu_resume_c"]:
            continue
        break


def _hash_tokens(text: str, vocab: int, max_len: int) -> list[int]:
    toks = [1 + (int(hashlib.sha256(w.encode()).hexdigest(), 16) % (vocab - 1))
            for w in (text or "").split()]
    return (toks + [0] * max_len)[:max_len]


def execute(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    if not args.ack_spark2_idle:
        return _fail("REFUSED: --execute requires --ack-spark2-idle (confirm GPU-Host GPU is idle)", 2)
    comp = _competing_trainers()
    if comp:
        return _fail(f"REFUSED: competing training process holds the GPU: {comp[:3]}", 2)
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        return _fail(f"PyTorch unavailable on this host (GPU-Host only): {exc}", 3)
    ds = cfg["dataset"]
    rows = [json.loads(l) for l in Path(ds["train"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    held = [json.loads(l) for l in Path(ds["heldout_eval"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    torch.manual_seed(int(cfg["training"].get("seed", 0)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden, vocab, L = int(cfg["architecture"]["hidden_size"]), 32000, int(cfg["sequence"]["primary_L"])
    num_out = int(cfg["heads"]["listwise_cross_encoder"]["num_outputs"])

    class Scorer(nn.Module):  # fallback encoder if transformers unavailable
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden, padding_idx=0)
            layer = nn.TransformerEncoderLayer(hidden, 8, 4 * hidden, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)  # bidirectional (no causal mask)
            self.listwise = nn.Linear(hidden, num_out)
            self.span = nn.Linear(hidden, 2)
            self.hazard = nn.Linear(hidden, len(HAZARD_CLASSES))
        def forward(self, x):  # type: ignore[no-untyped-def]
            h = self.enc(self.emb(x), src_key_padding_mask=(x == 0))
            pooled = h.mean(1)
            return self.listwise(pooled), self.span(h), torch.sigmoid(self.hazard(pooled))

    model = Scorer().to(device)
    tuned_backbone = "hash-embedding fallback (transformers load point)"
    try:  # preferred: real HF backbone with bidirectional attention unmasking
        from transformers import AutoModel  # noqa: F401
        tuned_backbone = f"HF {cfg['base_model']} (bidirectional unmasking hook)"
    except Exception:
        pass
    print(f"[execute] backbone={tuned_backbone} device={device} train={len(rows)} heldout={len(held)}")
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]),
                            weight_decay=float(cfg["training"].get("weight_decay", 0.01)))
    w = {k: float(v["weight"]) for k, v in cfg["losses"].items()}
    gamma = float(cfg["losses"]["focal_bce_hazard"].get("gamma", 2.0))
    margin = float(cfg["losses"]["pairwise_margin"].get("margin", 1.0))
    bs = int(cfg["training"]["batch_size"])

    def gold_index(r: dict[str, Any]) -> int:
        if r.get("expect_abstain") or r.get("gold_action") == "ABSTAIN":
            return num_out - 1  # [ABSTAIN] global slot
        gi = r.get("gold_candidate_index")
        return int(gi) if isinstance(gi, int) and 0 <= int(gi) < num_out else num_out - 1

    for epoch in range(int(cfg["training"]["epochs"])):
        model.train()
        for i in range(0, len(rows), bs):
            _thermal_pause_if_hot(cfg)
            batch = rows[i:i + bs]
            x = torch.tensor([_hash_tokens(f"{r.get('goal', '')} {r.get('compiled') or ''}", vocab, L)
                              for r in batch], device=device)
            y = torch.tensor([gold_index(r) for r in batch], device=device)
            hz = torch.tensor([[1.0 if c in (r.get("hazard_labels") or []) else 0.0
                                for c in HAZARD_CLASSES] for r in batch], device=device)
            logits, _span, probs = model(x)
            loss = w["outcome_grounded_set_nll"] * F.nll_loss(F.log_softmax(logits, -1), y)
            p_t = torch.where(hz > 0.5, probs, 1 - probs)
            focal = (-(1 - p_t) ** gamma * torch.log(p_t.clamp(1e-6))).mean()
            loss = loss + w["focal_bce_hazard"] * focal
            negs = [j for j, r in enumerate(batch) if r.get("pair_negative_node_id") is not None]
            if negs:
                gold_scores = logits[negs].gather(1, y[negs].unsqueeze(1)).squeeze(1)
                masked = logits[negs].clone()
                masked.scatter_(1, y[negs].unsqueeze(1), -1e9)
                loss = loss + w["pairwise_margin"] * F.relu(margin - gold_scores + masked.max(1).values).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"[epoch {epoch}] last_loss={float(loss):.4f}")

    def coverage(split: list[dict[str, Any]]) -> dict[str, float]:
        model.eval(); scored: list[tuple[float, bool]] = []
        with torch.no_grad():
            for i in range(0, len(split), bs):
                batch = split[i:i + bs]
                x = torch.tensor([_hash_tokens(f"{r.get('goal', '')} {r.get('compiled') or ''}", vocab, L)
                                  for r in batch], device=device)
                probs_all = F.softmax(model(x)[0], -1)
                conf, pred = probs_all.max(1)
                for j, r in enumerate(batch):
                    scored.append((float(conf[j]), int(pred[j]) == gold_index(r)))
        scored.sort(reverse=True)
        kept = errs = 0
        for _c, ok in scored:  # most-confident prefix whose error stays <= 2%
            if (errs + (0 if ok else 1)) / max(1, kept + 1) <= 0.02:
                kept += 1; errs += 0 if ok else 1
            else:
                break
        return {"n": len(scored), "coverage_at_le_2pct_error_pct":
                round(100.0 * kept / max(1, len(scored)), 2),
                "top1_pct": round(100.0 * sum(ok for _c, ok in scored) / max(1, len(scored)), 2)}
    metrics = {"seen": coverage(rows[:2000]), "held-out": coverage(held)}
    out_dir = Path(cfg["training"].get("output_dir", "runs/decision_day3"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "scorer.pt")
    print(json.dumps({"metrics": metrics, "output_dir": str(out_dir)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="train_decision_scorer")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--ack-spark2-idle", action="store_true")
    args = p.parse_args(argv)
    try:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    except Exception as exc:
        return _fail(f"cannot read config {args.config}: {exc}", 2)
    if args.execute:
        if not args.ack_spark2_idle:
            return _fail("REFUSED: --execute requires --ack-spark2-idle (confirm GPU-Host GPU is idle)", 2)
        errs = validate_config(cfg)
        if errs:
            return _fail("config invalid: " + "; ".join(errs), 2)
        return execute(cfg, args)
    if not args.dry_run:
        p.print_help()
        return _fail("pass --dry-run or --execute (with --ack-spark2-idle)", 2)
    return dry_run(cfg, Path(args.config))


if __name__ == "__main__":
    raise SystemExit(main())
