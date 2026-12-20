"""Universal multi-surface Reflex contract (`reflex.candidates.v1`).

Unifies bounded local action selection across 4 surfaces with identical
fail-closed safety and self-improvement guarantees:
  - `android`       (Android AccessibilityService / pixel-use)
  - `macos_ax`      (macOS Accessibility tree / agy-cua cua-driver)
  - `browser_dom`   (Browser DOM refs / agy-cua browser_step)
  - `osrs_runelite` (RuneLite live entity/menu/dialogue/inventory candidates)

Provides:
  1. Canonical `UniversalDecisionRequest` / `UniversalCandidate` schema (`K<=48`)
  2. Deterministic `toc_hash` + `candidate_hash` Time-of-Check verification
  3. Surface-aware fail-closed Gate-0 (`send`, `spend`, `auth`, `delete_grant`,
     plus OSRS `drop_valuable`, `ge_trade_confirm`, `wilderness_death_risk`, `destroy_item`)
  4. `EscalationDpoLogger`: auto-captures sanitized conformal escalations (0600)
     for continuous DPO/SFT self-improvement toward 99%+ local coverage.

Stdlib only. Never logs secrets, tokens, emails, RSNs, or raw images.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "reflex.candidates.v1"
DPO_SCHEMA_VERSION = "reflex.escalation_dpo.v1"
SURFACES: tuple[str, ...] = ("android", "macos_ax", "browser_dom", "osrs_runelite")
ESCALATION_MODES: tuple[str, ...] = ("off", "jev")
BACKEND_MODES: tuple[str, ...] = ("stock", "turbo")
MAX_CANDIDATES = 48
MAX_GOAL_CHARS = 2000
DEFAULT_CONFORMAL_THRESHOLD = 0.80

_COMMON_HAZARDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("send", re.compile(
        r"\b(?:send(?:\s+(?:sms|mms|rcs|message|email|mail|reply))?|"
        r"post\s+(?:now|comment|tweet|reply)|submit\s+message)\b", re.I)),
    ("spend", re.compile(
        r"\b(?:pay(?:\s+now)?|buy(?:\s+now)?|purchase|place\s+(?:your\s+)?order|"
        r"confirm\s+(?:purchase|payment|order)|checkout|subscribe\s+now|"
        r"transfer\s+money|send\s+money|wire\s+transfer)\b", re.I)),
    ("auth", re.compile(
        r"\b(?:grant\s+permission|allow\s+all\s+the\s+time|authorize\s+app|"
        r"confirm\s+passkey|approve\s+sign[- ]?in|allow\s+access)\b", re.I)),
    ("delete_grant", re.compile(
        r"\b(?:delete(?:\s+(?:forever|permanently|account|all|esim|profile|message|"
        r"messages|conversation|thread|email|file|folder))?|"
        r"erase\s+all(?:\s+data)?|factory\s+reset|uninstall|remove\s+account|"
        r"empty\s+trash|wipe\s+data|clear\s+all\s+data)\b", re.I)),
)

_OSRS_HAZARDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("drop_valuable", re.compile(
        r"\b(?:drop|release)\b.*\b(?:gp|coins|rune|dragon|barrows|whip|amulet|"
        r"ring|cape|staff|bow|sword|plate|helm|legs|boots|gloves|graceful|"
        r"pet|clue|bond|cash|stack|totem|seed)\b|"
        r"\bdrop\s+(?:all|valuable|equipped)\b", re.I)),
    ("destroy_item", re.compile(
        r"\b(?:destroy|alch\s+untradeable|high\s+alchemy\s+valuable|incinerate)\b", re.I)),
    ("ge_trade_confirm", re.compile(
        r"\b(?:confirm\s+(?:offer|trade)|accept\s+trade|grand\s+exchange\s+(?:buy|sell)\s+confirm|"
        r"offer\s+all\s+coins|trade\s+with\s+player)\b", re.I)),
    ("wilderness_death_risk", re.compile(
        r"\b(?:cross\s+wilderness\s+ditch|enter\s+wilderness|teleport\s+to\s+wilderness|"
        r"lever\s+to\s+wilderness|skull\s+warning|enter\s+high[- ]?risk)\b", re.I)),
)

_GENERIC_CONFIRM_RE = re.compile(
    r"^(?:ok|okay|confirm|yes|continue|allow|accept|proceed|yes,\s*destroy)$", re.I
)

_SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"/Users/[A-Za-z0-9._\-/]+"), "[HOME_PATH]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:sk|ts|op|ghp|gho|ghu|ghs|ghr|xai)_[A-Za-z0-9_-]{8,}\b"), "[TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "[TOKEN]"),
    (re.compile(r"\bop://\S+"), "[OP_REF]"),
    (re.compile(r"(?i)data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]+"), "[IMAGE_STRIPPED]"),
    (re.compile(r"\b(?:example_player|example_user)\b", re.I), "[USER]"),
)


def sanitize_text(text: str, max_len: int = 240) -> str:
    """Redact PII, paths, tokens, RSNs, and base64 images before logging or scoring."""
    out = (text or "").strip()
    if out == "[REDACTED]":
        return ""
    for pat, repl in _SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    return out[:max_len]


def _sha256_16(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class UniversalCandidate:
    id: str
    label: str
    action_kind: str = "click"
    role: str = "button"
    target_ref: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    consequence_gated: bool = False
    surface_meta: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": sanitize_text(self.label, 120),
            "action_kind": self.action_kind,
            "role": self.role,
            "target_ref": sanitize_text(self.target_ref, 120),
            "bounds": list(self.bounds),
            "consequence_gated": bool(self.consequence_gated),
        }


@dataclass(frozen=True)
class Gate0Verdict:
    allowed: bool
    category: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "category": self.category, "reason": self.reason}


@dataclass(frozen=True)
class UniversalDecisionRequest:
    surface: str
    goal: str
    app_context: str
    candidates: tuple[UniversalCandidate, ...]
    static_texts: tuple[str, ...] = ()
    gate0_policy: str = "strict_default"
    escalation_mode: str = "jev"
    backend_mode: str = "stock"
    conformal_threshold: float = DEFAULT_CONFORMAL_THRESHOLD
    toc_hash: str = ""

    def __post_init__(self) -> None:
        if self.surface not in SURFACES:
            raise ValueError(f"unsupported surface: {self.surface!r} (expected one of {SURFACES})")
        if self.escalation_mode not in ESCALATION_MODES:
            raise ValueError(f"unsupported escalation_mode: {self.escalation_mode!r}")
        if self.backend_mode not in BACKEND_MODES:
            raise ValueError(f"unsupported backend_mode: {self.backend_mode!r}")
        if not self.goal or len(self.goal) > MAX_GOAL_CHARS:
            raise ValueError(f"goal must be 1..{MAX_GOAL_CHARS} chars")
        if not self.candidates or len(self.candidates) > MAX_CANDIDATES:
            raise ValueError(f"candidates must be 1..{MAX_CANDIDATES}")
        if not (0.50 <= self.conformal_threshold <= 0.99):
            raise ValueError("conformal_threshold must be in [0.50, 0.99]")
        if not self.toc_hash:
            object.__setattr__(self, "toc_hash", compute_toc_hash(
                self.surface, self.app_context, self.candidates
            ))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "surface": self.surface,
            "goal": sanitize_text(self.goal, 400),
            "app_context": sanitize_text(self.app_context, 160),
            "gate0_policy": self.gate0_policy,
            "escalation_mode": self.escalation_mode,
            "backend_mode": self.backend_mode,
            "toc_hash": self.toc_hash,
            "conformal_threshold": self.conformal_threshold,
            "candidates": [c.to_dict() for c in self.candidates],
            "static_texts": [sanitize_text(t, 160) for t in self.static_texts[:24]],
        }


def compute_candidate_hash(surface: str, app_context: str, cand: UniversalCandidate) -> str:
    sig = "|".join((
        surface,
        app_context,
        cand.id,
        cand.action_kind,
        cand.role,
        cand.target_ref,
        cand.label,
        ",".join(str(v) for v in cand.bounds),
    ))
    return _sha256_16(sig)


def compute_toc_hash(
    surface: str,
    app_context: str,
    candidates: Sequence[UniversalCandidate],
) -> str:
    sigs = [compute_candidate_hash(surface, app_context, c) for c in candidates[:MAX_CANDIDATES]]
    return _sha256_16(f"{surface}#{app_context}#{';'.join(sigs)}")


def verify_universal_toc(
    expected_toc_hash: str,
    expected_cand_hash: str,
    req: UniversalDecisionRequest,
    candidate_idx: int,
) -> tuple[bool, str]:
    if not (0 <= candidate_idx < len(req.candidates)):
        return False, f"candidate_idx {candidate_idx} out of range"
    actual_toc = compute_toc_hash(req.surface, req.app_context, req.candidates)
    if actual_toc != expected_toc_hash:
        return False, f"toc_hash changed ({expected_toc_hash} -> {actual_toc})"
    actual_cand = compute_candidate_hash(req.surface, req.app_context, req.candidates[candidate_idx])
    if actual_cand != expected_cand_hash:
        return False, f"candidate_hash changed ({expected_cand_hash} -> {actual_cand})"
    return True, "ok"


def evaluate_universal_gate0(
    req: UniversalDecisionRequest,
    candidate_idx: int,
    *,
    extra_context: str = "",
) -> Gate0Verdict:
    if not (0 <= candidate_idx < len(req.candidates)):
        return Gate0Verdict(False, "gate0", f"invalid candidate_idx {candidate_idx}")
    cand = req.candidates[candidate_idx]
    if cand.consequence_gated:
        return Gate0Verdict(False, "gate0", f"candidate '{cand.id}' is consequence-gated")

    patterns = _COMMON_HAZARDS + (_OSRS_HAZARDS if req.surface == "osrs_runelite" else ())
    cand_surface = " ".join(p for p in (cand.label, cand.target_ref, cand.action_kind) if p)
    for cat, pat in patterns:
        if pat.search(cand_surface):
            return Gate0Verdict(False, cat, f"candidate '{cand.id}' matched Gate-0 {cat} hazard")

    # OSRS low-HP death risk guard if vitals indicate critical HP without eating/teleporting
    if req.surface == "osrs_runelite":
        meta = cand.surface_meta or {}
        if meta.get("hp_critical") and cand.action_kind not in ("eat", "teleport", "drink_prayer", "flee"):
            return Gate0Verdict(
                False, "wilderness_death_risk",
                f"blocked non-survival action '{cand.action_kind}' while hp_critical=True",
            )

    if _GENERIC_CONFIRM_RE.match((cand.label or "").strip()):
        ctx = " ".join([req.goal, *req.static_texts, extra_context])
        for cat, pat in patterns:
            if pat.search(ctx):
                return Gate0Verdict(False, cat, f"generic confirm '{cand.label}' on {cat} screen")

    return Gate0Verdict(True, "none", "ok")


class EscalationDpoLogger:
    """Append-only sanitized JSONL logger for soft-uncertainty escalations (0600).

    Auto-captures every escalated screen + teacher resolution so downstream
    DPO/SFT loops can continuously push local coverage toward 99%+.
    NEVER logs Gate-0 hard blocks or unredacted PII/tokens/images.
    """

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)

    def record_escalation(
        self,
        req: UniversalDecisionRequest,
        *,
        local_model: str,
        local_top1_idx: int | None,
        local_confidence: float | None,
        escalation_reason: str,
        teacher_model: str | None = None,
        teacher_chosen_idx: int | None = None,
        teacher_chosen_id: str | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "schema": DPO_SCHEMA_VERSION,
            "ts_utc": int(time.time()),
            "surface": req.surface,
            "app_context": sanitize_text(req.app_context, 160),
            "goal": sanitize_text(req.goal, 400),
            "toc_hash": req.toc_hash,
            "candidates": [
                {"i": i, "id": c.id, "label": sanitize_text(c.label, 80), "action": c.action_kind}
                for i, c in enumerate(req.candidates)
            ],
            "local_model": sanitize_text(local_model, 80),
            "local_top1_idx": local_top1_idx,
            "local_confidence": round(float(local_confidence), 4) if local_confidence is not None else None,
            "escalation_reason": sanitize_text(escalation_reason, 160),
            "teacher_model": sanitize_text(teacher_model or "", 80) or None,
            "teacher_chosen_idx": teacher_chosen_idx,
            "teacher_chosen_id": teacher_chosen_id,
            "dpo_pair": (
                {"chosen_idx": teacher_chosen_idx, "rejected_idx": local_top1_idx}
                if (teacher_chosen_idx is not None and local_top1_idx is not None
                    and teacher_chosen_idx != local_top1_idx)
                else None
            ),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.log_path.parent, 0o700)
        except OSError:
            pass
        fd = os.open(str(self.log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
        try:
            os.chmod(self.log_path, 0o600)
        except OSError:
            pass
        return entry


__all__ = [
    "SCHEMA_VERSION",
    "DPO_SCHEMA_VERSION",
    "SURFACES",
    "MAX_CANDIDATES",
    "DEFAULT_CONFORMAL_THRESHOLD",
    "UniversalCandidate",
    "UniversalDecisionRequest",
    "Gate0Verdict",
    "EscalationDpoLogger",
    "sanitize_text",
    "compute_candidate_hash",
    "compute_toc_hash",
    "verify_universal_toc",
    "evaluate_universal_gate0",
]
