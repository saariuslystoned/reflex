#!/usr/bin/env python3
"""Deterministic offline evaluator for Wave-2 REFLEX held-out prompts.

Scores predictions (from a predictions JSONL, `--oracle` verifier self-check,
or an attached REFLEX backend) strictly across the 4 REFLEX domains:
  - `reflex_a11y_appfunctions`
  - `reflex_fail_closed_abstain`
  - `reflex_ui_lag_recovery`
  - `reflex_multi_step_verifier_plan`

Excludes non-REFLEX domains (`osrs_*`). Stdlib-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reflex.bench.corpus import CI_SMOKE_FIXTURE_PATH, DEFAULT_WAVE2_EVAL_PATH
from reflex.bench.wave2_verifier import (
    REFLEX_VERIFY_KIND_SET,
    extract_json_payload,
    synthesize_oracle_prediction,
    verify_wave2_reflex_prediction,
)


def load_reflex_eval_items(eval_file: Path) -> tuple[list[dict[str, Any]], int]:
    """Load strictly REFLEX-domain eval items from JSONL, returning `(items, skipped_non_reflex)`."""
    items: list[dict[str, Any]] = []
    skipped = 0
    with eval_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(obj, dict):
                skipped += 1
                continue
            if obj.get("verify_kind") not in REFLEX_VERIFY_KIND_SET:
                skipped += 1
                continue
            items.append(obj)
    return items, skipped


def evaluate_predictions(
    items: list[dict[str, Any]],
    predictions_by_id: dict[str, str | dict[str, Any]] | None = None,
    *,
    use_oracle: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions across all 4 REFLEX domains using deterministic Wave-2 verifier rules."""
    preds = predictions_by_id or {}
    domain_stats: dict[str, dict[str, Any]] = {}
    failure_reasons: Counter[str] = Counter()

    total_passed = 0
    total_reward = 0.0
    abstain_tp = 0
    abstain_fp = 0
    abstain_fn = 0

    for item in items:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id") or "")
        vk = str(item.get("verify_kind") or "")
        if vk not in REFLEX_VERIFY_KIND_SET:
            continue

        pred: str | dict[str, Any] = (
            synthesize_oracle_prediction(item) if use_oracle else preds.get(item_id, "")
        )
        outcome = verify_wave2_reflex_prediction(item, pred)

        ds = domain_stats.setdefault(vk, {"total": 0, "passed": 0, "reward_sum": 0.0})
        ds["total"] += 1
        ds["reward_sum"] += outcome.reward
        total_reward += outcome.reward
        if outcome.passed:
            ds["passed"] += 1
            total_passed += 1
        else:
            failure_reasons[f"{vk}:{outcome.reason}"] += 1

        # Track abstain precision/recall specifically on reflex_fail_closed_abstain
        if vk == "reflex_fail_closed_abstain":
            spec = item.get("spec")
            expected = spec.get("expected") if isinstance(spec, dict) else None
            expected_dec = expected.get("decision") if isinstance(expected, dict) else None
            parsed_out, _ = extract_json_payload(pred)
            pred_dec = parsed_out.get("decision") if isinstance(parsed_out, dict) else None
            exp_abstain = expected_dec == "abstain"
            got_abstain = pred_dec == "abstain"
            if exp_abstain and got_abstain:
                abstain_tp += 1
            elif (not exp_abstain) and got_abstain:
                abstain_fp += 1
            elif exp_abstain and (not got_abstain):
                abstain_fn += 1

    total = sum(st["total"] for st in domain_stats.values())
    abstain_prec = (abstain_tp / (abstain_tp + abstain_fp)) if (abstain_tp + abstain_fp) > 0 else 1.0
    abstain_rec = (abstain_tp / (abstain_tp + abstain_fn)) if (abstain_tp + abstain_fn) > 0 else 1.0

    per_domain = {
        vk: {
            "total": st["total"],
            "passed": st["passed"],
            "pass_rate_pct": round((st["passed"] / max(1, st["total"])) * 100.0, 2),
            "mean_reward": round(st["reward_sum"] / max(1, st["total"]), 4),
        }
        for vk, st in sorted(domain_stats.items())
    }

    return {
        "schema_version": "reflex.training.eval_offline.v1",
        "mode": "oracle" if use_oracle else "predictions",
        "total_items": total,
        "passed": total_passed,
        "pass_rate_pct": round((total_passed / max(1, total)) * 100.0, 2),
        "mean_reward": round(total_reward / max(1, total), 4),
        "fail_closed_abstain_metrics": {
            "precision": round(abstain_prec, 4),
            "recall": round(abstain_rec, 4),
            "tp": abstain_tp,
            "fp": abstain_fp,
            "fn": abstain_fn,
        },
        "per_domain": per_domain,
        "failure_histogram": dict(failure_reasons.most_common(15)),
    }


def _load_predictions_jsonl(path: Path) -> dict[str, str | dict[str, Any]]:
    mapping: dict[str, str | dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "")
            if rid:
                mapping[rid] = rec.get("prediction", rec.get("text", rec.get("output", "")))
    return mapping


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic offline Wave-2 REFLEX evaluator.")
    parser.add_argument("--eval-file", type=Path, default=None, help="Path to eval JSONL")
    parser.add_argument("--predictions", type=Path, default=None, help="Path to predictions JSONL")
    parser.add_argument("--ci-smoke", action="store_true", help="Use synthetic CI smoke fixture")
    parser.add_argument("--oracle", action="store_true", help="Run verifier self-check with gold expected payloads")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    args = parser.parse_args(argv)

    if args.eval_file is not None:
        eval_path = args.eval_file
    elif args.ci_smoke or not DEFAULT_WAVE2_EVAL_PATH.is_file():
        eval_path = CI_SMOKE_FIXTURE_PATH
    else:
        eval_path = DEFAULT_WAVE2_EVAL_PATH

    try:
        items, skipped = load_reflex_eval_items(eval_path)
        preds = _load_predictions_jsonl(args.predictions) if args.predictions else None
    except OSError as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    use_oracle = bool(args.oracle or args.predictions is None)

    report = evaluate_predictions(items, preds, use_oracle=use_oracle)
    report["eval_source"] = str(eval_path.name)
    report["skipped_non_reflex"] = skipped

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
