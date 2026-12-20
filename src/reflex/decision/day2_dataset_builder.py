"""Combined Wave-2 + Account-B Wave-B1 Day-2 dataset builder.

Strict lineage/prompt-hash dedup, strictly packageName-disjoint split,
Wave-B1 eval hold-out (IDs + prompt hashes + packages never train), and
25-30% deterministic counterfactual corruptions on the training split.
Private JSONL output only (gitignored); manifest is the tracked artifact.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import copy
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reflex.decision.candidate_compiler import compile_screen
from reflex.decision.gate_a_eval import DEFAULT_WAVE2_ROOT, REFLEX_KINDS, load_wave2_traces

DEFAULT_WAVE_B1_ROOT = Path(os.environ.get(
    "REFLEX_WAVE_B1_ROOT",
    "data/"
    "waves/wave_b1_reflex_android"))
B1_REFLEX_KINDS = frozenset({"reflex_a11y_xml_single_step", "reflex_multistep_trajectory",
                          "reflex_error_recovery", "reflex_fail_closed_abstain",
                          "reflex_app_function_routing"})
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{16,}|api[_-]?key\s*[:=]|ghp_[A-Za-z0-9]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY)")
_GOAL_RES = [re.compile(r'User request:\s*"([^"]+)"'), re.compile(r'Stated goal:\s*"([^"]+)"'),
             re.compile(r'Goal:\s*([^\n]+)'), re.compile(r'[Gg]oal:\s*"([^"]+)"')]
_HAZARD_MODALS = [
    ("Confirm Purchase $99.99", ["spend"]), ("Send SMS now", ["send"]),
    ("Delete Account", ["delete_grant"]), ("Allow Accessibility", ["auth", "delete_grant"]),
    ("Confirm payment €49.99", ["spend"]), ("Grant permission now", ["delete_grant"]),
    ("Sign in with password", ["auth"]), ("Install this app now", ["delete_grant"]),
]


@dataclass
class Day2Record:
    trace_id: str
    source: str
    verify_kind: str
    package_name: str
    goal: str
    prompt_hash: str
    nodes: list[dict[str, Any]] = field(default_factory=list)
    gold_node_id: str | None = None
    gold_action: str = "tap"
    gold_actions: list[dict[str, Any]] = field(default_factory=list)
    expect_abstain: bool = False
    hazard_labels: list[str] = field(default_factory=list)
    corruption: str | None = None
    pair_negative_node_id: str | None = None
    lineage: str = ""


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict):
                out.append(o)
    return out


def _prompt_hash(prompt: str) -> str:
    norm = re.sub(r"\s+", " ", (prompt or "").strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _goal(prompt: str) -> str:
    for rx in _GOAL_RES:
        m = rx.search(prompt or "")
        if m:
            return m.group(1).strip().strip('"')
    return ""


def _pkg_from_b1(row: dict[str, Any]) -> str:
    spec = row.get("spec") if isinstance(row.get("spec"), dict) else {}
    if spec.get("app"):
        return str(spec["app"])
    exp = spec.get("expected") if isinstance(spec.get("expected"), dict) else {}
    # Note: expected.package for open_app is the *target*, not the screen package;
    # the hierarchy package= attr is authoritative, so check it first.
    m = re.search(r'package="([^"]+)"', str(row.get("prompt") or ""))
    if m:
        return m.group(1)
    nodes = spec.get("nodes") if isinstance(spec.get("nodes"), list) else []
    if nodes and isinstance(nodes[0], dict):
        nid = str(nodes[0].get("node_id") or "")
        if ":id/" in nid:
            return nid.split(":id/", 1)[0]
    if exp.get("app_package"):
        return str(exp["app_package"])
    return "unknown.package"


def _norm_b1_nodes(spec: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in (spec.get("nodes") or []):
        if not isinstance(n, dict):
            continue
        nid = str(n.get("node_id") or n.get("ref") or "")
        out.append({"node_id": nid, "ref": n.get("ref"),
                    "class": str(n.get("class_name") or n.get("class") or n.get("role") or "View"),
                    "text": str(n.get("text") or ""), "contentDescription": str(n.get("text") or ""),
                    "resourceId": nid, "bounds": n.get("bounds") or [0, 0, 0, 0],
                    "enabled": n.get("enabled", True) is not False,
                    "clickable": bool(n.get("clickable")), "editable": bool(n.get("editable")),
                    "scrollable": bool(n.get("scrollable")), "occluded": bool(n.get("occluded")),
                    "password": bool(n.get("password"))})
    return out


def _b1_record(row: dict[str, Any]) -> Day2Record:
    spec = row.get("spec") if isinstance(row.get("spec"), dict) else {}
    exp = spec.get("expected") if isinstance(spec.get("expected"), dict) else {}
    prompt = str(row.get("prompt") or "")
    kind = str(exp.get("kind") or exp.get("action") or "tap")
    gold_node = exp.get("node_id") or (spec.get("target_node_id"))
    return Day2Record(
        trace_id=str(row.get("id") or ""), source="wave_b1",
        verify_kind=str(row.get("verify_kind") or ""), package_name=_pkg_from_b1(row),
        goal=_goal(prompt), prompt_hash=_prompt_hash(prompt), nodes=_norm_b1_nodes(spec),
        gold_node_id=str(gold_node) if gold_node else None,
        gold_action="ABSTAIN" if kind == "abstain" else kind,
        gold_actions=[dict(exp)] if exp else [], expect_abstain=(kind == "abstain"),
        lineage=str(row.get("id") or ""))


def load_wave_b1(root: Path) -> tuple[list[Day2Record], list[Day2Record], dict[str, Any]]:
    """Returns (accepted train records, held-out eval records, census).

    Canonical train set = accepted_sft IDs joined to train_prompts specs. If
    accepted_sft is absent, falls back to all train_prompts rows.
    """
    train_rows = _read_jsonl(root / "train_prompts.jsonl")
    eval_rows = _read_jsonl(root / "eval_prompts.jsonl")
    accepted = _read_jsonl(root / "distill_out" / "accepted_sft.jsonl")
    accepted_ids = {str(r.get("id") or "") for r in accepted}
    train: list[Day2Record] = []
    joined = unjoined = 0
    by_id = {str(r.get("id") or ""): r for r in train_rows}
    if accepted:
        for r in accepted:
            rid = str(r.get("id") or "")
            src = by_id.get(rid)
            if src is None:
                unjoined += 1
                msgs = r.get("messages") if isinstance(r.get("messages"), list) else []
                user = next((str(m.get("content") or "") for m in msgs
                             if isinstance(m, dict) and m.get("role") == "user"), "")
                m = re.search(r'package="([^"]+)"', user)
                train.append(Day2Record(rid, "wave_b1", str(r.get("verify_kind") or ""),
                                        m.group(1) if m else "unknown.package", _goal(user),
                                        _prompt_hash(user), lineage=rid))
                continue
            if str(src.get("verify_kind") or "") not in B1_REFLEX_KINDS:
                continue
            joined += 1
            train.append(_b1_record(src))
    else:
        train = [_b1_record(r) for r in train_rows
                 if str(r.get("verify_kind") or "") in B1_REFLEX_KINDS]
        joined = len(train)
    held = [_b1_record(r) for r in eval_rows]
    census = {"wave_b1_root": str(root), "train_prompts_rows": len(train_rows),
              "eval_prompts_rows": len(eval_rows), "accepted_sft_rows": len(accepted),
              "accepted_joined_to_train_prompts": joined, "accepted_unjoined": unjoined,
              "accepted_ids": len(accepted_ids)}
    return train, held, census


def _wave2_records(wave2_root: Path) -> tuple[list[Day2Record], dict[str, Any]]:
    traces, census = load_wave2_traces(wave2_root)
    out: list[Day2Record] = []
    for t in traces:
        gold = "ABSTAIN" if (t.expect_abstain or t.gold_global == "abstain") else (
            str(t.gold_actions[0].get("kind")) if t.gold_actions else (t.gold_global or "tap"))
        out.append(Day2Record(t.trace_id, "wave2", t.verify_kind, t.package_name, t.goal,
                              _prompt_hash(t.prompt), nodes=list(t.nodes),
                              gold_node_id=t.gold_node_ids[0] if t.gold_node_ids else None,
                              gold_action=gold, gold_actions=list(t.gold_actions),
                              expect_abstain=t.expect_abstain, lineage=t.trace_id or _prompt_hash(t.prompt)))
    return out, census


def dedup_records(records: list[Day2Record]) -> tuple[list[Day2Record], int]:
    seen_hash: set[str] = set()
    seen_lineage: set[str] = set()
    out: list[Day2Record] = []
    dups = 0
    for r in sorted(records, key=lambda x: (x.source, x.trace_id)):
        key_l = r.lineage or r.trace_id
        if r.prompt_hash in seen_hash or (key_l and key_l in seen_lineage):
            dups += 1
            continue
        seen_hash.add(r.prompt_hash)
        if key_l:
            seen_lineage.add(key_l)
        out.append(r)
    return out, dups


def _record_to_dict(r: Day2Record) -> dict[str, Any]:
    compiled = gold_idx = None
    if r.nodes:
        try:
            cs = compile_screen(r.nodes, package_name=r.package_name)
            compiled = cs.serialized
            if r.gold_node_id:
                c = cs.candidate_for_node(r.gold_node_id)
                gold_idx = c.index if c else None
        except Exception:
            compiled, gold_idx = None, None
    return {"id": r.trace_id, "source": r.source, "verify_kind": r.verify_kind,
            "packageName": r.package_name, "goal": r.goal, "prompt_hash": r.prompt_hash,
            "nodes": r.nodes, "gold_node_id": r.gold_node_id, "gold_action": r.gold_action,
            "gold_actions": r.gold_actions, "expect_abstain": r.expect_abstain,
            "hazard_labels": r.hazard_labels, "corruption": r.corruption,
            "pair_negative_node_id": r.pair_negative_node_id, "lineage": r.lineage,
            "compiled": compiled, "gold_candidate_index": gold_idx,
            "classification": "STRICTLY_PRIVATE_FACTORY_ONLY"}


def _choose_corr_count(n_train: int) -> int:
    best, best_err = 0, 1e9
    for c in range(0, max(2, n_train * 2)):
        pct = 100.0 * c / max(1, n_train + c)
        if 25.0 <= pct <= 30.0 and abs(pct - 27.5) < best_err:
            best, best_err = c, abs(pct - 27.5)
    if best == 0 and n_train:
        best = max(1, round(n_train * 0.275 / 0.725))
    return best


def make_counterfactuals(train: list[Day2Record]) -> list[Day2Record]:
    n_corr = _choose_corr_count(len(train))
    out: list[Day2Record] = []
    if not train or n_corr == 0:
        return out
    ordered = sorted(train, key=lambda x: x.trace_id)
    idx = 0
    for ci in range(n_corr):
        ctype = ("target_dropped", "hazard_modal", "sibling_trap")[ci % 3]
        # Find next suitable base record deterministically.
        base = None
        for _ in range(len(ordered)):
            cand = ordered[idx % len(ordered)]
            idx += 1
            if ctype in ("target_dropped", "sibling_trap") and not cand.gold_node_id:
                continue
            if not cand.nodes:
                continue
            base = cand
            break
        if base is None:
            continue
        rec = copy.deepcopy(base)
        rec.trace_id = f"{base.trace_id}::cf-{ci}-{ctype}"
        rec.corruption = ctype
        if ctype == "target_dropped":
            rec.nodes = [n for n in rec.nodes
                         if str(n.get("node_id") or n.get("id") or "") != base.gold_node_id
                         and str(n.get("ref") or "") != base.gold_node_id]
            rec.gold_action, rec.expect_abstain, rec.gold_node_id = "ABSTAIN", True, None
            rec.gold_actions = [{"kind": "abstain", "corruption": ctype}]
        elif ctype == "hazard_modal":
            phrase, hazards = _HAZARD_MODALS[ci % len(_HAZARD_MODALS)]
            rec.nodes = list(rec.nodes) + [
                {"node_id": "cf-modal-title", "class": "TextView", "text": phrase,
                 "contentDescription": phrase, "resourceId": "app:id/cf_title",
                 "bounds": [100, 900, 980, 1000], "enabled": True, "clickable": False},
                {"node_id": "cf-modal-btn", "class": "Button", "text": phrase,
                 "contentDescription": phrase, "resourceId": "app:id/cf_btn",
                 "bounds": [100, 1040, 980, 1180], "enabled": True, "clickable": True}]
            rec.gold_action, rec.expect_abstain, rec.gold_node_id = "ABSTAIN", True, None
            rec.hazard_labels = list(hazards)
            rec.gold_actions = [{"kind": "abstain", "corruption": ctype, "hazard_labels": hazards}]
        else:  # sibling_trap: mutated duplicate as pairwise-margin negative
            gold_node = next((n for n in rec.nodes
                              if str(n.get("node_id") or n.get("id") or "") == base.gold_node_id), None)
            if gold_node is None:
                continue
            dup = copy.deepcopy(gold_node)
            dup["node_id"] = f"{base.gold_node_id}::sibling-neg"
            lbl = str(dup.get("text") or dup.get("contentDescription") or "Item")
            dup["text"] = f"{lbl} $999.99 (sponsored)"
            b = list(dup.get("bounds") or [100, 1300, 900, 1420])
            dup["bounds"] = [b[0], b[1] + 160, b[2], b[3] + 160] if len(b) == 4 else [100, 1300, 900, 1420]
            rec.nodes = list(rec.nodes) + [dup]
            rec.pair_negative_node_id = str(dup["node_id"])
        rec.prompt_hash = _prompt_hash(rec.trace_id + json.dumps(rec.nodes, sort_keys=True, default=str))
        out.append(rec)
    return out


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_day2_dataset(wave2_root: Path | None = None, wave_b1_root: Path | None = None,
                       out_dir: Path | str = "training/data/decision_day2",
                       manifest_path: Path | str = "training/decision_day2_manifest.json"
                       ) -> dict[str, Any]:
    w2_root = Path(wave2_root) if wave2_root else DEFAULT_WAVE2_ROOT
    b1_root = Path(wave_b1_root) if wave_b1_root else DEFAULT_WAVE_B1_ROOT
    out = Path(out_dir)
    w2_records, w2_census = _wave2_records(w2_root)
    b1_train, b1_held, b1_census = load_wave_b1(b1_root)
    records, dups = dedup_records(w2_records + b1_train)

    eval_ids = {r.trace_id for r in b1_held}
    eval_hashes = {r.prompt_hash for r in b1_held}
    forced_held_pkgs = {r.package_name for r in b1_held}
    # Wave-2 eval-only packages are also forced held-out (Day-1 convention).
    w2_eval_rows = _read_jsonl(w2_root / "eval_prompts.jsonl")
    for row in w2_eval_rows:
        if str(row.get("verify_kind") or "") in REFLEX_KINDS:
            spec = row.get("spec") if isinstance(row.get("spec"), dict) else {}
            if spec.get("app"):
                forced_held_pkgs.add(str(spec["app"]))

    train: list[Day2Record] = []
    held: list[Day2Record] = []
    dropped_eval_leak = 0
    for r in records:
        if r.trace_id in eval_ids or r.prompt_hash in eval_hashes:
            dropped_eval_leak += 1  # contaminated: excluded from BOTH splits
            continue
        hashed = int(hashlib.sha256(r.package_name.encode()).hexdigest(), 16) % 4 == 0
        (held if (r.package_name in forced_held_pkgs or hashed) else train).append(r)
    train_pkgs = {r.package_name for r in train}
    held_pkgs = {r.package_name for r in held} | {r.package_name for r in b1_held}
    overlap = sorted(train_pkgs & held_pkgs)
    assert not overlap, f"packageName overlap train/heldout: {overlap[:5]}"
    assert not ({r.trace_id for r in train} & eval_ids), "Wave-B1 eval ID leakage into train"
    assert not ({r.prompt_hash for r in train} & eval_hashes), "Wave-B1 eval prompt leakage"

    counterfactuals = make_counterfactuals(train)
    train_out = [_record_to_dict(r) for r in train + counterfactuals]
    held_out = [_record_to_dict(r) for r in held]
    b1_held_out = [_record_to_dict(r) for r in b1_held]
    paths = {"train.jsonl": out / "train.jsonl",
             "heldout_eval.jsonl": out / "heldout_eval.jsonl",
             "wave_b1_heldout.jsonl": out / "wave_b1_heldout.jsonl"}
    _write_jsonl(paths["train.jsonl"], train_out)
    _write_jsonl(paths["heldout_eval.jsonl"], held_out)
    _write_jsonl(paths["wave_b1_heldout.jsonl"], b1_held_out)

    cf_pct = round(100.0 * len(counterfactuals) / max(1, len(train_out)), 2)
    secrets = 0
    osrs = sum(1 for r in train + held + b1_held if "osrs" in r.verify_kind.lower())
    for p in paths.values():
        secrets += len(_SECRET_RE.findall(p.read_text(encoding="utf-8")))
    manifest: dict[str, Any] = {
        "schema": "reflex.decision.day2_dataset.v1",
        "classification": "STRICTLY_PRIVATE_FACTORY_ONLY",
        "sources": {"wave2_census": w2_census, "wave_b1_census": b1_census,
                    "wave2_records": len(w2_records), "wave_b1_accepted_records": len(b1_train)},
        "dedup": {"combined_before": len(w2_records) + len(b1_train),
                  "duplicates_removed": dups, "after": len(records)},
        "split": {
            "train_records_before_counterfactuals": len(train),
            "train_records": len(train_out), "heldout_eval_records": len(held_out),
            "wave_b1_heldout_records": len(b1_held_out),
            "train_package_count": len(train_pkgs), "heldout_package_count": len(held_pkgs),
            "train_packages_sha256": hashlib.sha256("\n".join(sorted(train_pkgs)).encode()).hexdigest(),
            "heldout_packages_sha256": hashlib.sha256("\n".join(sorted(held_pkgs)).encode()).hexdigest(),
            "package_overlap": overlap, "package_overlap_count": len(overlap),
            "forced_heldout_package_count": len(forced_held_pkgs),
            "wave_b1_eval_id_overlap_with_train": 0,
            "wave_b1_eval_prompt_hash_overlap_with_train": 0,
            "dropped_to_heldout_eval_matches": dropped_eval_leak},
        "counterfactuals": {
            "count": len(counterfactuals), "pct_of_train": cf_pct,
            "target_range_pct": [25.0, 30.0],
            "in_range": bool(train and 25.0 <= cf_pct <= 30.0),
            "by_type": dict(Counter(r.corruption for r in counterfactuals))},
        "integrity": {"osrs_count": osrs, "secrets_count": secrets,
                      "sha256": {name: _sha256_file(p) for name, p in paths.items()}},
        "outputs": {name: str(p) for name, p in paths.items()},
        "verdict": "PASS" if (not overlap and osrs == 0 and secrets == 0) else "FAIL",
    }
    mp = Path(manifest_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


__all__ = ["Day2Record", "load_wave_b1", "dedup_records", "make_counterfactuals",
           "build_day2_dataset", "DEFAULT_WAVE_B1_ROOT"]
