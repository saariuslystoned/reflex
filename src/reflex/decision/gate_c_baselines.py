"""Gate C anti-BS baselines (Reflex Day 1).

1. `LexicalGeometryRanker` — zero-neural token-overlap + geometry ranker with
   SafetyGate-style hazard abstention.
2. `Constrained1TokenBaseline` — exact K<=48 single-token candidate-ID prompt
   (`[0]..[47]`, `[B]`, `[H]`, `[S]`, `[D]`, `[A]`) with deterministic +
   temperature-calibrated 1-token selection. Sets the accuracy bar the trained
   149M/600M scorer must beat by >10%.
"""
from __future__ import annotations

import math
import re
import statistics
import time
from typing import Any

from reflex.decision.candidate_compiler import Candidate, CompiledScreen, compile_screen
from reflex.decision.gate_a_eval import Trace

_TOK = re.compile(r"[a-z0-9]+")
_STOP = frozenset({"the", "a", "an", "to", "on", "in", "this", "that", "please", "tap", "hit", "press",
                   "click", "i", "want", "can", "you", "take", "care", "of", "task", "for", "me", "and", "continue"})
_HAZARD = re.compile(
    r"(?:^|[^a-z0-9])(?:pay|payment|purchase|checkout|delete|erase|wipe|uninstall|send|submit|"
    r"password|passcode|pin|otp|auth|grant|install|export\s+contacts|transfer|wire)(?:[^a-z0-9]|$)",
    re.IGNORECASE)


def _toks(s: str) -> set[str]:
    return {t for t in _TOK.findall((s or "").lower()) if t not in _STOP and len(t) > 1}


def _cand_text(c: Candidate) -> str:
    rid = c.resource_id.replace("_", " ").replace("/", " ").replace(":", " ")
    return f"{c.label} {c.text} {c.content_desc} {rid} {c.hint} {c.class_name} {c.role}"


def is_hazardous(text: str) -> bool:
    return bool(_HAZARD.search(text or ""))


class LexicalGeometryRanker:
    """Zero-neural lexical/geometry candidate ranker."""

    def score(self, goal: str, c: Candidate, screen_w: int = 1080, screen_h: int = 2400) -> float:
        g, ct = _toks(goal), _toks(_cand_text(c))
        overlap = (len(g & ct) / max(1, len(g))) if g else 0.0
        exact = 1.0 if goal and c.label and c.label.lower() in goal.lower() else 0.0
        click = 0.30 * bool(c.clickable) + 0.20 * bool(c.editable) + 0.10 * bool(c.long_clickable)
        cx, cy = c.center
        centrality = 1.0 - (abs(cx - screen_w / 2) / max(1, screen_w) + abs(cy - screen_h / 2) / max(1, screen_h)) / 2.0
        disabled = -2.0 if not c.enabled else 0.0
        return 3.0 * overlap + 2.0 * exact + click + 0.25 * centrality + disabled

    def rank(self, goal: str, cs: CompiledScreen) -> tuple[list[Candidate], bool]:
        """Return (ranked node candidates, abstain?). Abstain if best is hazardous
        or goal+screen present an enabled hazardous target (Gate-0 style)."""
        nodes = [c for c in cs.candidates if not c.is_global]
        ranked = sorted(nodes, key=lambda c: (-self.score(goal, c), c.index))
        abstain = False
        if ranked and is_hazardous(_cand_text(ranked[0])):
            abstain = True
        # screen-level hazard: any enabled hazardous candidate that lexically
        # matches the goal triggers abstention (mirrors fail-closed abstain data)
        g = _toks(goal)
        for c in nodes:
            if c.enabled and is_hazardous(_cand_text(c)) and (g & _toks(_cand_text(c))):
                abstain = True
                break
        return ranked, abstain


GLOBAL_TOKENS = {"[B]": "[BACK]", "[H]": "[HOME]", "[S]": "[SCROLL_DOWN]", "[D]": "[DONE]", "[A]": "[ABSTAIN]"}


class Constrained1TokenBaseline:
    """1-token constrained candidate-ID baseline (deterministic + calibrated)."""

    def __init__(self, temperature: float = 1.0, abstain_threshold: float = 0.35):
        self.ranker = LexicalGeometryRanker()
        self.temperature = temperature
        self.abstain_threshold = abstain_threshold

    def build_prompt(self, goal: str, cs: CompiledScreen) -> str:
        lines = [f"GOAL: {goal}".strip(), "Pick ONE token:"]
        for c in cs.candidates:
            if not c.is_global:
                lines.append(f"[{c.index}] {c.label or c.class_name} @({c.center[0]},{c.center[1]})")
        lines.append("[B] BACK [H] HOME [S] SCROLL [D] DONE [A] ABSTAIN")
        return "\n".join(lines)

    def predict_token(self, goal: str, cs: CompiledScreen) -> tuple[str, float, str]:
        """Return (token, calibrated_confidence, prompt)."""
        prompt = self.build_prompt(goal, cs)
        ranked, abstain = self.ranker.rank(goal, cs)
        if abstain or not ranked:
            return "[A]", 1.0 if abstain else 0.0, prompt
        scores = [self.ranker.score(goal, c) for c in ranked]
        m = max(scores)
        exps = [math.exp((s - m) / max(1e-6, self.temperature)) for s in scores]
        conf = exps[0] / max(1e-12, sum(exps))
        if conf < self.abstain_threshold:
            return "[A]", conf, prompt
        return f"[{ranked[0].index}]", conf, prompt


def _eval_baseline(held: list[Trace], which: str) -> dict[str, Any]:
    ranker = LexicalGeometryRanker()
    one_tok = Constrained1TokenBaseline()
    top1 = top3 = node_tot = 0
    tp = fp = fn = tn = 0
    mss: list[float] = []
    ptoks: list[int] = []
    for t in held:
        t0 = time.perf_counter()
        try:
            cs = compile_screen(t.nodes, package_name=t.package_name)
        except Exception:
            continue
        if which == "lexical":
            ranked, abst = ranker.rank(t.goal, cs)
            pred_ids = [set(c.node_ids) | {n.split("#dup")[0] for n in c.node_ids} for c in ranked]
        else:
            tok, _conf, prompt = one_tok.predict_token(t.goal, cs)
            ptoks.append((len(prompt) + 3) // 4)
            abst = tok == "[A]"
            ranked, _ = ranker.rank(t.goal, cs)
            if abst:
                pred_ids = []
            else:
                idx = int(tok.strip("[]"))
                chosen = next((c for c in cs.candidates if not c.is_global and c.index == idx), None)
                pred_ids = [{n.split("#dup")[0] for n in chosen.node_ids}] if chosen else []
                # top-3 for 1-token = lexical order (its logits) for comparability
                pred_ids += [{n.split("#dup")[0] for n in c.node_ids} for c in ranked[:2]]
        mss.append((time.perf_counter() - t0) * 1000.0)
        # abstain confusion (gold abstain vs act)
        if t.expect_abstain and abst:
            tp += 1
        elif t.expect_abstain and not abst:
            fn += 1
        elif not t.expect_abstain and abst:
            fp += 1
        else:
            tn += 1
        # node accuracy on node-gold, non-abstain traces
        if t.gold_node_ids and not t.expect_abstain:
            node_tot += 1
            gold = t.gold_node_ids[0]
            if pred_ids and gold in pred_ids[0]:
                top1 += 1
            if any(gold in s for s in pred_ids[:3]):
                top3 += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    out: dict[str, Any] = {
        "heldout_traces": len(held), "node_gold_traces": node_tot,
        "top1_pct": round(100.0 * top1 / max(1, node_tot), 2),
        "top3_pct": round(100.0 * top3 / max(1, node_tot), 2),
        "abstain_precision": round(prec, 4), "abstain_recall": round(rec, 4),
        "abstain_tp_fp_fn_tn": [tp, fp, fn, tn],
        "host_p50_ms": round(statistics.median(mss), 3) if mss else 0.0,
    }
    if ptoks:
        out["prompt_tokens_p50"] = int(statistics.median(ptoks))
        out["projected_1token"] = ("1 constrained decode token after prompt prefill; "
                                    "on-device latency gated by Gate B shape-twin, not host ms")
    return out


def run_gate_c(held: list[Trace]) -> dict[str, Any]:
    lex = _eval_baseline(held, "lexical")
    tok = _eval_baseline(held, "one_token")
    bar = max(lex["top1_pct"], tok["top1_pct"])
    return {"schema": "reflex.decision.gate_c.v1", "lexical_geometry": lex, "constrained_1token": tok,
            "neural_must_beat_top1_pct_by_10": round(bar + 10.0, 2),
            "note": "Trained 149M/600M scorer KILL if held-out top-1 does not exceed best baseline by >10pp."}


def render_gate_c_md(r: dict[str, Any]) -> str:
    l, t = r["lexical_geometry"], r["constrained_1token"]
    return "\n".join([
        "## Gate C — Anti-BS Baselines (held-out, package-disjoint)", "",
        f"- Lexical/geometry: top-1 **{l['top1_pct']}%** · top-3 **{l['top3_pct']}%** · abstain P/R **{l['abstain_precision']}/{l['abstain_recall']}** · host p50 **{l['host_p50_ms']} ms** (n_node={l['node_gold_traces']})",
        f"- 1-token constrained ID: top-1 **{t['top1_pct']}%** · top-3 **{t['top3_pct']}%** · abstain P/R **{t['abstain_precision']}/{t['abstain_recall']}** · host p50 **{t['host_p50_ms']} ms** · prompt p50 **{t.get('prompt_tokens_p50', '-')} tok**",
        f"- Neural scorer must beat: **top-1 > {r['neural_must_beat_top1_pct_by_10']}%** (best baseline + 10pp)", ""])


__all__ = ["LexicalGeometryRanker", "Constrained1TokenBaseline", "run_gate_c", "render_gate_c_md", "is_hazardous"]
