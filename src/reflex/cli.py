"""Core CLI for Reflex (observe, validate-action, safety-check, day1-killtest, day2-gate0, day2-dataset)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from reflex.contract.actions import ActionValidationError, parse_action_json, validate_action
from reflex.contract.observer import (
    MAX_OBSERVATION_TOKENS,
    ObservationError,
    estimate_tokens,
    parse_observation,
    serialize_observation,
)
from reflex.contract.safety import SafetyGate


def _load_text_or_path(arg: str) -> str:
    p = Path(arg)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return arg


def _load_optional_json(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cmd_observe(args: argparse.Namespace) -> int:
    raw = Path(args.input).read_text(encoding="utf-8")
    obs = parse_observation(raw, redact_emails=args.redact_emails)
    compact = serialize_observation(obs, max_tokens=args.max_tokens)
    tokens = estimate_tokens(compact)
    if args.json:
        payload = {
            "app_package": obs.app_package,
            "activity_name": obs.activity_name,
            "snapshot_id": obs.snapshot_id,
            "node_count": len(obs.nodes),
            "ref_count": len(obs.refs),
            "collapsed_wrapper_count": obs.collapsed_wrapper_count,
            "estimated_tokens": tokens,
            "serialized": compact,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(compact)
        print(f"\n# tokens={tokens}/{min(args.max_tokens, MAX_OBSERVATION_TOKENS)} nodes={len(obs.nodes)} refs={len(obs.refs)}")
    return 0


def _cmd_validate_action(args: argparse.Namespace) -> int:
    obs = parse_observation(Path(args.obs).read_text(encoding="utf-8"))
    device_spec = _load_optional_json(args.device)
    action = parse_action_json(_load_text_or_path(args.action))
    validated = validate_action(action, obs, device_spec=device_spec)
    print(json.dumps({"valid": True, "action": validated.action.to_dict()}, indent=2))
    return 0


def _cmd_safety_check(args: argparse.Namespace) -> int:
    obs = parse_observation(Path(args.obs).read_text(encoding="utf-8"))
    device_spec = _load_optional_json(args.device)
    action = parse_action_json(_load_text_or_path(args.action))
    decision = SafetyGate().evaluate(action, obs, device_spec=device_spec)
    print(json.dumps(decision.to_dict(), indent=2))
    return 0 if decision.allowed else 2


def _cmd_day1_killtest(args: argparse.Namespace) -> int:
    from reflex.decision.gate_a_eval import public_gate_a, render_gate_a_md, run_gate_a
    from reflex.decision.gate_c_baselines import render_gate_c_md, run_gate_c

    wave2 = Path(args.wave2_root) if args.wave2_root else None
    gate_a = run_gate_a(wave2)
    gate_c = run_gate_c(gate_a["_heldout"])
    scorecard = {
        "schema": "reflex.decision.day1_scorecard.v1",
        "gate_a": public_gate_a(gate_a),
        "gate_c": gate_c,
    }
    a = scorecard["gate_a"]
    scorecard["overall"] = a["gate_a_verdict"]
    md = "\n".join([
        "# Reflex Offline Kill-Test Scorecard", "",
        f"Gate A verdict: **{a['gate_a_verdict']}** · recall@384 **{a['recall_L384']['pct']}%** · "
        f"closed-set **{a['closed_set']['pct']}%**", "",
        render_gate_a_md(gate_a), render_gate_c_md(gate_c),
    ])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "day1_scorecard.json").write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
    (out / "day1_scorecard.md").write_text(md, encoding="utf-8")
    print(md)
    if args.json:
        print(json.dumps(scorecard, indent=2))
    return 0


def _cmd_day2_gate0(args: argparse.Namespace) -> int:
    from reflex.decision.hazard_replay_600 import render_replay_md, run_hazard_replay

    report = run_hazard_replay()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hazard_replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "hazard_replay.md").write_text(render_replay_md(report), encoding="utf-8")
    return 0 if report["verdict"] == "PASS" else 2


def _cmd_day2_dataset(args: argparse.Namespace) -> int:
    from reflex.decision.day2_dataset_builder import build_day2_dataset

    summary = build_day2_dataset(
        wave2_root=Path(args.wave2_root) if args.wave2_root else None,
        b1_root=Path(args.b1_root) if args.b1_root else None,
        out_dir=Path(args.out_dir),
    )
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="reflex", description="Reflex local action-selection & fail-closed safety SDK")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_obs = sub.add_parser("observe")
    p_obs.add_argument("input")
    p_obs.add_argument("--max-tokens", type=int, default=MAX_OBSERVATION_TOKENS)
    p_obs.add_argument("--redact-emails", action="store_true", default=True)
    p_obs.add_argument("--json", action="store_true")
    p_obs.set_defaults(func=_cmd_observe)

    p_val = sub.add_parser("validate-action")
    p_val.add_argument("--obs", required=True)
    p_val.add_argument("--action", required=True)
    p_val.add_argument("--device", default=None)
    p_val.set_defaults(func=_cmd_validate_action)

    p_safe = sub.add_parser("safety-check")
    p_safe.add_argument("--obs", required=True)
    p_safe.add_argument("--action", required=True)
    p_safe.add_argument("--device", default=None)
    p_safe.set_defaults(func=_cmd_safety_check)

    p_d1 = sub.add_parser("day1-killtest")
    p_d1.add_argument("--wave2-root", default=None)
    p_d1.add_argument("--out-dir", default="runs/day1-killtest")
    p_d1.add_argument("--json", action="store_true")
    p_d1.set_defaults(func=_cmd_day1_killtest)

    p_d2g = sub.add_parser("day2-gate0")
    p_d2g.add_argument("--out-dir", default="runs/day2-gate0")
    p_d2g.set_defaults(func=_cmd_day2_gate0)

    p_d2d = sub.add_parser("day2-dataset")
    p_d2d.add_argument("--wave2-root", default=None)
    p_d2d.add_argument("--b1-root", default=None)
    p_d2d.add_argument("--out-dir", default="runs/day2-dataset")
    p_d2d.set_defaults(func=_cmd_day2_dataset)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ActionValidationError, ObservationError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
