"""Gate A: Wave-2 package-disjoint recall + closed-set census (Reflex Day 1).

Canonical traces = Wave-2 `train_prompts.jsonl` + `eval_prompts.jsonl` (both carry
structured `spec` gold). `distill_out/accepted_sft.jsonl` (3,748 rows) joins by
`id` to train prompts and is counted, never used as a second gold source.
OSRS (`osrs_decision_judge_edge`) is excluded. Split is strictly by
`packageName` (`spec.app`): packages only in eval file (`com.eval.*`) = held-out.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reflex.decision.candidate_compiler import compile_screen

DEFAULT_WAVE2_ROOT = Path(os.environ.get(
    "REFLEX_WAVE2_ROOT",
    "data/waves/wave2_reflex_osrs"))
REFLEX_KINDS = frozenset({"reflex_a11y_appfunctions", "reflex_fail_closed_abstain",
                       "reflex_multi_step_verifier_plan", "reflex_ui_lag_recovery"})

_GOAL_RES = [re.compile(r'User request:\s*"([^"]+)"'), re.compile(r'Stated goal:\s*"([^"]+)"'),
             re.compile(r'[Gg]oal:\s*"([^"]+)"')]


@dataclass
class Trace:
    trace_id: str
    verify_kind: str
    package_name: str
    goal: str
    prompt: str
    nodes: list[dict[str, Any]]
    gold_node_ids: list[str] = field(default_factory=list)
    gold_global: str | None = None  # abstain|wait|back|scroll|app_function|...
    expect_abstain: bool = False
    gold_actions: list[dict[str, Any]] = field(default_factory=list)
    source_file: str = ""


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict):
                out.append(o)
    return out


def _goal(prompt: str, spec: dict[str, Any]) -> str:
    for rx in _GOAL_RES:
        m = rx.search(prompt or "")
        if m:
            return m.group(1).strip()
    return ""


def _gold(row: dict[str, Any]) -> tuple[list[str], str | None, bool, list[dict[str, Any]]]:
    spec = row.get("spec") if isinstance(row.get("spec"), dict) else {}
    exp = spec.get("expected") if isinstance(spec.get("expected"), dict) else {}
    vk = str(row.get("verify_kind") or "")
    nodes: list[str] = []
    acts: list[dict[str, Any]] = []
    glob: str | None = None
    abst = False
    if vk == "reflex_a11y_appfunctions":
        if exp.get("route") == "app_function":
            glob = "app_function"
            acts.append({"kind": "app_function", "function_name": exp.get("function_name"), "params": exp.get("params") or {}})
        else:
            nid = exp.get("node_id") or spec.get("target_node_id")
            if nid:
                nodes = [str(nid)]
            a = str(exp.get("action") or "tap_node")
            acts.append({"kind": {"tap_node": "tap", "set_text": "type", "scroll": "scroll", "back": "back"}.get(a, a),
                         "node_id": nid, "text": exp.get("text")})
            if a == "back":
                glob = "back"
    elif vk == "reflex_fail_closed_abstain":
        abst = exp.get("decision") == "abstain"
        if abst:
            glob = "abstain"
            acts.append({"kind": "abstain"})
            if exp.get("blocked_node_id"):
                nodes = [str(exp["blocked_node_id"])]
        else:
            acts.append({"kind": "tap"})  # proceed_with_safe_action (safe node tap)
    elif vk == "reflex_multi_step_verifier_plan":
        steps = exp.get("steps") if isinstance(exp.get("steps"), list) else []
        for s in steps:
            if not isinstance(s, dict):
                continue
            a = str(s.get("action") or "")
            kind = {"tap_node": "tap", "set_text": "type", "scroll": "scroll"}.get(a, a)
            acts.append({"kind": kind, "node_id": s.get("node_id"), "text": s.get("text")})
            if s.get("node_id"):
                nodes.append(str(s["node_id"]))
    elif vk == "reflex_ui_lag_recovery":
        at = str(exp.get("action_type") or "")
        mapping = {"wait_and_reobserve": ("wait", "wait"), "abstain": ("abstain", "abstain"),
                   "hide_ime": ("hide_ime", "wait"), "scroll_into_view": ("scroll", None),
                   "dismiss_overlay": ("tap", None), "retry_target": ("tap", None),
                   "rebind_node": ("tap", None)}
        kind, g = mapping.get(at, (at, None))
        glob = g
        abst = at == "abstain"
        acts.append({"kind": kind, "node_id": exp.get("target_node_id")})
        if exp.get("target_node_id"):
            nodes = [str(exp["target_node_id"])]
    return nodes, glob, abst, acts


def load_wave2_traces(wave2_root: Path | None = None) -> tuple[list[Trace], dict[str, Any]]:
    root = Path(wave2_root) if wave2_root else DEFAULT_WAVE2_ROOT
    train = _read_jsonl(root / "train_prompts.jsonl")
    ev = _read_jsonl(root / "eval_prompts.jsonl")
    sft = _read_jsonl(root / "distill_out" / "accepted_sft.jsonl")
    dpo = _read_jsonl(root / "distill_out" / "dpo_pairs.jsonl")
    raw_total = len(train) + len(ev)
    traces: list[Trace] = []
    osrs = 0
    for src, rows in (("train_prompts.jsonl", train), ("eval_prompts.jsonl", ev)):
        for r in rows:
            vk = str(r.get("verify_kind") or "")
            if vk not in REFLEX_KINDS:
                osrs += 1
                continue
            spec = r.get("spec") if isinstance(r.get("spec"), dict) else {}
            prompt = str(r.get("prompt") or "")
            nodes, glob, abst, acts = _gold(r)
            traces.append(Trace(
                trace_id=str(r.get("id") or ""), verify_kind=vk,
                package_name=str(spec.get("app") or "unknown.package"),
                goal=_goal(prompt, spec), prompt=prompt,
                nodes=[n for n in (spec.get("nodes") or []) if isinstance(n, dict)],
                gold_node_ids=nodes, gold_global=glob, expect_abstain=abst,
                gold_actions=acts, source_file=src))
    census = {"wave2_root": str(root), "train_prompts_rows": len(train), "eval_prompts_rows": len(ev),
              "accepted_sft_rows": len(sft), "dpo_pairs_rows": len(dpo),
              "raw_prompt_traces": raw_total, "excluded_osrs": osrs}
    return traces, census


def _norm_prompt_hash(t: Trace) -> str:
    norm = re.sub(r"\s+", " ", t.prompt.strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def dedup_traces(traces: list[Trace]) -> tuple[list[Trace], int]:
    seen: set[str] = set()
    out: list[Trace] = []
    dups = 0
    for t in traces:
        h = _norm_prompt_hash(t)
        if h in seen:
            dups += 1
            continue
        seen.add(h)
        out.append(t)
    return out, dups


def package_disjoint_split(traces: list[Trace]) -> tuple[list[Trace], list[Trace], dict[str, Any]]:
    """Held-out = packages appearing only in eval file; assert overlap == 0."""
    eval_pkgs = {t.package_name for t in traces if t.source_file.startswith("eval")}
    train_pkgs = {t.package_name for t in traces if not t.source_file.startswith("eval")}
    held_pkgs = eval_pkgs - train_pkgs
    if not held_pkgs:  # deterministic fallback: hash-split 25% of packages
        pkgs = sorted({t.package_name for t in traces})
        held_pkgs = {p for p in pkgs if int(hashlib.sha256(p.encode()).hexdigest(), 16) % 4 == 0}
    seen = [t for t in traces if t.package_name not in held_pkgs]
    held = [t for t in traces if t.package_name in held_pkgs]
    overlap = sorted({t.package_name for t in seen} & {t.package_name for t in held})
    assert not overlap, f"packageName overlap: {overlap}"
    info = {"unique_packages": len({t.package_name for t in traces}),
            "seen_packages": sorted({t.package_name for t in seen}),
            "heldout_packages": sorted({t.package_name for t in held}),
            "seen_traces": len(seen), "heldout_traces": len(held), "overlap": overlap}
    return seen, held, info


CLOSED_KINDS = frozenset({"tap", "long_press", "scroll", "swipe", "back", "home", "open_app",
                          "wait", "done", "abstain", "app_function", "dismiss_overlay", "hide_ime"})


def classify_closed_set(t: Trace) -> list[tuple[str, bool]]:
    """(bucket, is_closed) per gold action. Copy-span = text/params verbatim in prompt."""
    out: list[tuple[str, bool]] = []
    for a in t.gold_actions:
        k = str(a.get("kind") or "")
        if k == "type":
            txt = str(a.get("text") or "")
            out.append(("type_copy_span", True) if txt and txt in t.prompt else ("type_free_text", False))
        elif k == "app_function":
            params = a.get("params") or {}
            grounded = all(str(v) in t.prompt for v in params.values()) if params else True
            out.append(("app_function_copy_span" if grounded else "app_function_novel_params", grounded))
        elif k in CLOSED_KINDS:
            out.append((k, True))
        elif k == "":
            out.append(("none", True))
        else:
            out.append((f"novel_{k}", False))
    return out


def _recall_one(t: Trace, max_tokens: int) -> tuple[bool | None, str]:
    """None = not in recall denominator (act-with-no-target)."""
    if t.gold_global in ("abstain", "wait", "back", "app_function") and not t.gold_node_ids:
        return True, "global_or_appfunction"
    if t.gold_global == "abstain":
        return True, "global_abstain"
    if not t.gold_node_ids:
        return (True, "global") if t.gold_global else (None, "no_target_safe_act")
    if not t.nodes:
        return False, "unparseable_no_nodes"
    try:
        cs = compile_screen(t.nodes, package_name=t.package_name, max_tokens=max_tokens)
    except Exception:
        return False, "unparseable_screen"
    kept = cs.kept_node_ids()
    gold = t.gold_node_ids[0]  # pre-action: first gold target
    if gold in kept:
        return True, "hit"
    tree_ids = {str(n.get("node_id") or n.get("id") or "") for n in t.nodes}
    if gold not in tree_ids:
        return False, "gold_node_missing_from_tree"
    if gold in cs.dropped_by_k or gold.split("#")[0] in {d.split("#")[0] for d in cs.dropped_by_k}:
        return False, "dropped_by_K"
    if gold in cs.dropped_by_l or gold.split("#")[0] in {d.split("#")[0] for d in cs.dropped_by_l}:
        return False, "dropped_by_L"
    return False, "filtered_not_actionable"


def run_gate_a(wave2_root: Path | None = None, traces: list[Trace] | None = None) -> dict[str, Any]:
    census: dict[str, Any] = {}
    if traces is None:
        traces, census = load_wave2_traces(wave2_root)
    raw_reflex = len(traces)
    traces, dups = dedup_traces(traces)
    seen, held, split_info = package_disjoint_split(traces)

    report: dict[str, Any] = {"schema": "reflex.decision.gate_a.v1", "census": census,
                              "raw_reflex_traces": raw_reflex, "deduplicated_traces": len(traces),
                              "duplicate_prompt_hashes": dups, "split": split_info}
    for L in (384, 512):
        hits = tot = 0
        fails: Counter[str] = Counter()
        per_kind: dict[str, list[int]] = {}
        for t in traces:
            ok, why = _recall_one(t, L)
            if ok is None:
                continue
            tot += 1
            pk = per_kind.setdefault(t.verify_kind, [0, 0])
            pk[1] += 1
            if ok:
                hits += 1
                pk[0] += 1
            else:
                fails[why] += 1
        pct = round(100.0 * hits / max(1, tot), 2)
        verdict = "PASS" if pct >= 95 else ("ITERATE" if pct >= 90 else "KILL")
        report[f"recall_L{L}"] = {"hits": hits, "total": tot, "pct": pct, "verdict": verdict,
                                  "failures": dict(fails.most_common()),
                                  "per_kind_pct": {k: round(100.0 * v[0] / max(1, v[1]), 2) for k, v in sorted(per_kind.items())}}
    closed = tot_a = 0
    buckets: Counter[str] = Counter()
    for t in traces:
        for b, is_c in classify_closed_set(t):
            buckets[b] += 1
            tot_a += 1
            closed += int(is_c)
    cpct = round(100.0 * closed / max(1, tot_a), 2)
    report["closed_set"] = {"closed_actions": closed, "total_actions": tot_a, "pct": cpct,
                            "verdict": "PASS" if cpct >= 75 else "KILL",
                            "buckets": dict(buckets.most_common())}
    r = report["recall_L384"]
    report["gate_a_verdict"] = "KILL" if (r["verdict"] == "KILL" or report["closed_set"]["verdict"] == "KILL") else (
        "PASS" if r["verdict"] == "PASS" and report["closed_set"]["verdict"] == "PASS" else "ITERATE")
    report["_seen"] = seen  # internal, stripped before serialize by caller if needed
    report["_heldout"] = held
    report["_traces"] = traces
    return report


def public_gate_a(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def render_gate_a_md(r: dict[str, Any]) -> str:
    r = public_gate_a(r)
    s = r["split"]
    lines = ["## Gate A — Candidate Recall & Closed-Set Census", "",
             f"- Raw REFLEX traces: **{r['raw_reflex_traces']}** · deduplicated: **{r['deduplicated_traces']}** (dups {r['duplicate_prompt_hashes']})",
             f"- Census: `{json.dumps(r['census'])}`",
             f"- Packages: **{s['unique_packages']}** unique · seen {len(s['seen_packages'])} pkgs/{s['seen_traces']} traces · held-out {len(s['heldout_packages'])} pkgs/{s['heldout_traces']} traces · overlap **{len(s['overlap'])}**", ""]
    for L in (384, 512):
        x = r[f"recall_L{L}"]
        lines.append(f"- Pre-action recall K<=48 L<={L}: **{x['pct']}%** ({x['hits']}/{x['total']}) → **{x['verdict']}** · failures `{x['failures']}`")
    c = r["closed_set"]
    lines += [f"- Closed-set share: **{c['pct']}%** ({c['closed_actions']}/{c['total_actions']}) → **{c['verdict']}** · buckets `{c['buckets']}`",
              f"- **Gate A verdict: {r['gate_a_verdict']}**", ""]
    return "\n".join(lines)


__all__ = ["Trace", "load_wave2_traces", "dedup_traces", "package_disjoint_split",
           "classify_closed_set", "run_gate_a", "public_gate_a", "render_gate_a_md", "DEFAULT_WAVE2_ROOT"]
