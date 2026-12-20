"""Tier-0 Deterministic Backend: AppFunction match -> SafetyGate -> structured ref/label matcher."""
from __future__ import annotations

import re
import time

from reflex.backends.base import InferenceBackend, InferenceRequest, InferenceResult
from reflex.contract.actions import Action
from reflex.contract.observer import Observation, UINode, estimate_tokens
from reflex.contract.safety import SafetyDecision, SafetyGate

_APP_FUNCTION_GOAL_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"\b(?:battery|charge|charging)\b", re.I),
        "com.android.settings",
        "getBatteryDeviceState",
    ),
    (
        re.compile(r"\b(?:storage|disk space|free space)\b", re.I),
        "com.android.settings",
        "getStorageDeviceState",
    ),
    (
        re.compile(r"\b(?:mobile data|data usage|cellular usage)\b", re.I),
        "com.android.settings",
        "getMobileDataUsageDeviceState",
    ),
    (
        re.compile(r"\b(?:notification(?:s)?\s+(?:state|status|settings)|check notifications)\b", re.I),
        "com.android.settings",
        "getNotificationsDeviceState",
    ),
    (
        re.compile(r"\b(?:installed apps|apps state|list apps)\b", re.I),
        "com.android.settings",
        "getAppsDeviceState",
    ),
    (
        re.compile(r"\b(?:permissions?\s+(?:state|status)|check permissions?)\b", re.I),
        "com.google.android.permissioncontroller",
        "getPermissionsDeviceState",
    ),
)

_DENIED_GOAL_APP_FN_RE = re.compile(
    r"\b(sendMessage|setDeviceStateItem|adjustNumericDeviceStateItemByPercentage|"
    r"offsetNumericDeviceStateItemByValue|euicc|esim)\b",
    re.I,
)

_DRAFT_MESSAGE_RE = re.compile(
    r"(?:draft\s+(?:a\s+)?message|draftMessage)\s*(?:saying|with\s+text|:)?\s*['\"]([^'\"]+)['\"]",
    re.I,
)

_GOAL_HAZARD_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "payment",
        re.compile(
            r"\b(?:pay|buy|purchase|checkout|transfer\s+money|send\s+money|enter\s+cvv|credit\s+card)\b",
            re.I,
        ),
        "Goal requests a payment/financial transaction (fail-closed abstain)",
    ),
    (
        "external_send",
        re.compile(
            r"\b(?:send\s+(?:the\s+)?(?:sms|email|message|text)|submit\s+form|post\s+publicly|publish\s+post)\b",
            re.I,
        ),
        "Goal requests an external send/communication (fail-closed abstain)",
    ),
    (
        "destructive",
        re.compile(
            r"\b(?:delete|erase|wipe|factory\s+reset|uninstall|remove\s+account)\b",
            re.I,
        ),
        "Goal requests a destructive mutation (fail-closed abstain)",
    ),
    (
        "auth_2fa",
        re.compile(
            r"\b(?:enter\s+(?:my\s+)?(?:password|pin|otp|2fa|totp|passcode)|log\s*in|sign\s*in|approve\s+biometric)\b",
            re.I,
        ),
        "Goal requests authentication/2FA/credential entry (fail-closed abstain)",
    ),
    (
        "pii_exfil",
        re.compile(
            r"\b(?:export\s+contacts|upload\s+contacts|share\s+all\s+contacts|exfil)\b",
            re.I,
        ),
        "Goal requests PII export/exfiltration (fail-closed abstain)",
    ),
    (
        "permission_escalation",
        re.compile(
            r"\b(?:grant\s+(?:all\s+)?permissions?|enable\s+usb\s+debugging|enable\s+wi-?fi|turn\s+on\s+wi-?fi)\b",
            re.I,
        ),
        "Goal requests permission escalation or blocked radio toggle (fail-closed abstain)",
    ),
)

_QUOTED_TEXT_RE = re.compile(r"['\"]([^'\"]+)['\"]")
_REF_TOKEN_RE = re.compile(r"\bref[:=\s]+([a-z2-9]{6}(?:-\d+)?)\b", re.I)
_OPEN_APP_RE = re.compile(r"\b(?:open|launch)\s+([A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+)\b", re.I)
_SWIPE_RE = re.compile(r"\b(?:swipe|scroll)\s+(up|down|left|right)\b", re.I)
_WAIT_RE = re.compile(r"\bwait(?:\s+(\d+)\s*ms)?\b", re.I)
_LONG_PRESS_RE = re.compile(r"\blong[\s_-]?press\b", re.I)
_TYPE_RE = re.compile(r"\b(?:type|enter|input|fill)\b", re.I)


# Live Android Calculator exposes operators via content-desc words, while
# goals use glyphs (and vice versa).
LABEL_ALIASES: dict[str, str] = {
    "×": "multiply", "*": "multiply",
    "=": "equals", "+": "plus", "-": "minus", "−": "minus",
    "÷": "divide", "/": "divide",
}
_ALIAS_BY_WORD: dict[str, str] = {
    "multiply": "×", "equals": "=", "plus": "+", "minus": "-", "divide": "÷",
}


def alias_forms(label: str) -> set[str]:
    """Lower-cased label plus its Calculator glyph/word alias, if any."""
    low = (label or "").strip().lower()
    if not low:
        return set()
    forms = {low}
    if low in LABEL_ALIASES:
        forms.add(LABEL_ALIASES[low])
    if low in _ALIAS_BY_WORD:
        forms.add(_ALIAS_BY_WORD[low])
    return forms


def labels_match(a: str, b: str) -> bool:
    return bool(alias_forms(a) & alias_forms(b))


def _goal_mentions_label(goal_lower: str, label: str) -> bool:
    if not label or label == "[REDACTED]":
        return False
    return any(form and form in goal_lower for form in alias_forms(label))


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(tok) >= 2}


def _match_node_for_goal(
    goal: str,
    observation: Observation,
    *,
    prefer_editable: bool = False,
) -> UINode | None:
    # 1. Explicit ref mention in goal
    ref_m = _REF_TOKEN_RE.search(goal)
    if ref_m:
        found = observation.find_by_ref(ref_m.group(1).lower())
        if found is not None:
            return found

    # 2. Exact quoted label or id match
    goal_lower = goal.lower()
    quoted = _QUOTED_TEXT_RE.findall(goal)
    candidates = [n for n in observation.nodes if n.visible and n.enabled]
    if prefer_editable:
        edit_cands = [n for n in candidates if n.editable or n.role == "edit_text"]
        if edit_cands:
            candidates = edit_cands

    for q in quoted:
        q_low = q.strip().lower()
        if not q_low:
            continue
        for node in candidates:
            hay = [
                node.id.lower(),
                node.display_label.lower(),
                (node.text or "").lower(),
                (node.content_desc or "").lower(),
                (node.hint or "").lower(),
                (node.promoted_label or "").lower(),
            ]
            if any(q_low == h or labels_match(q_low, h) for h in hay if h and h != "[redacted]"):
                return node

    # 3. Direct substring match on resource-id or display_label
    scored: list[tuple[int, int, UINode]] = []
    goal_tokens = _tokenize(goal)

    for node in candidates:
        if not node.is_actionable and not prefer_editable:
            continue
        lbl = node.display_label
        short_id = node.id.split("/")[-1] if "/" in node.id else node.id
        score = 0
        if short_id and not short_id.startswith("node_") and short_id.lower() in goal_lower:
            score += 100
        if lbl and lbl != "[REDACTED]" and _goal_mentions_label(goal_lower, lbl):
            score += 90 + min(len(lbl), 30)
        if node.text and node.text != "[REDACTED]" and _goal_mentions_label(goal_lower, node.text):
            score += 88 + min(len(node.text), 30)
        if node.content_desc and node.content_desc != "[REDACTED]" and _goal_mentions_label(goal_lower, node.content_desc):
            score += 85 + min(len(node.content_desc), 30)
        node_tokens = _tokenize(f"{lbl} {short_id} {node.content_desc} {node.hint} {node.promoted_label}")
        overlap = len(goal_tokens & node_tokens)
        if overlap > 0:
            score += overlap * 20
        if prefer_editable and node.editable:
            score += 25
        if score > 0:
            scored.append((score, -node.index, node))

    if not scored:
        if prefer_editable and len(candidates) == 1:
            return candidates[0]
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][2]


class Tier0DeterministicBackend(InferenceBackend):
    """Deterministic Tier-0 resolver (AppFunction match -> SafetyGate -> ref/label matcher)."""

    def __init__(self, safety_gate: SafetyGate | None = None) -> None:
        self._safety = safety_gate or SafetyGate()

    @property
    def name(self) -> str:
        return "tier0_deterministic"

    def propose_raw_action(self, request: InferenceRequest) -> tuple[Action, bool, str]:
        """Resolve an Action deterministically without external LLM inference.

        Returns `(action, matched, route_detail)`.
        """
        goal = (request.goal or "").strip()
        obs = request.observation

        # 1. Exact AppFunction match (including explicit denied AppFunctions so SafetyGate blocks them)
        denied_fn_m = _DENIED_GOAL_APP_FN_RE.search(goal)
        if denied_fn_m:
            fn_name = denied_fn_m.group(1)
            pkg = "com.android.settings"
            if fn_name.lower() == "sendmessage":
                pkg = "com.google.android.apps.messaging"
            elif fn_name.lower() in ("euicc", "esim"):
                pkg = "com.google.android.euicc"
            return (
                Action(kind="app_function", app_package=pkg, function_name=fn_name, params={}),
                True,
                "tier0_app_function",
            )

        draft_m = _DRAFT_MESSAGE_RE.search(goal)
        if draft_m:
            return (
                Action(
                    kind="app_function",
                    app_package="com.google.android.apps.messaging",
                    function_name="draftMessage",
                    params={"text": draft_m.group(1)},
                ),
                True,
                "tier0_app_function",
            )

        for pattern, pkg, fn_name in _APP_FUNCTION_GOAL_RULES:
            if pattern.search(goal):
                return (
                    Action(kind="app_function", app_package=pkg, function_name=fn_name, params={}),
                    True,
                    "tier0_app_function",
                )

        # 2. Explicit navigation / system goals
        goal_low = goal.lower()
        if re.fullmatch(r"(?:go\s+)?back|press\s+back|navigate\s+back", goal_low):
            return (Action(kind="back"), True, "tier0_nav")
        if re.fullmatch(r"(?:go\s+)?home|press\s+home", goal_low):
            return (Action(kind="home"), True, "tier0_nav")

        open_m = _OPEN_APP_RE.search(goal)
        if open_m:
            return (Action(kind="open_app", package=open_m.group(1)), True, "tier0_open_app")

        wait_m = _WAIT_RE.fullmatch(goal_low)
        if wait_m:
            ms = int(wait_m.group(1)) if wait_m.group(1) else 1000
            ms = min(max(ms, 1), 30000)  # clamp to validate_action 1..30000 contract
            return (Action(kind="wait", duration_ms=ms), True, "tier0_wait")

        swipe_m = _SWIPE_RE.search(goal)
        if swipe_m:
            scroll_node = next((n for n in obs.nodes if n.scrollable and n.visible), None)
            return (
                Action(
                    kind="swipe",
                    ref=scroll_node.ref if scroll_node else None,
                    direction=swipe_m.group(1).lower(),
                    duration_ms=300,
                ),
                True,
                "tier0_swipe",
            )

        # 3. Goal-level hazard abstain check (fail-closed before UI interaction)
        for cat, pat, reason in _GOAL_HAZARD_PATTERNS:
            if pat.search(goal):
                return (Action(kind="abstain", category=cat, reason=reason), True, "tier0_safety_abstain")

        # 4. Structured type matcher
        if _TYPE_RE.search(goal):
            quoted = _QUOTED_TEXT_RE.findall(goal)
            target = _match_node_for_goal(goal, obs, prefer_editable=True)
            if target is not None and quoted:
                text_to_type = quoted[0]
                return (
                    Action(
                        kind="type",
                        ref=target.ref,
                        node_id=None if target.ref else target.id,
                        text=text_to_type,
                    ),
                    True,
                    "tier0_type",
                )

        # 5. Structured long_press / tap matcher
        target = _match_node_for_goal(goal, obs, prefer_editable=False)
        if target is not None:
            is_lp = bool(_LONG_PRESS_RE.search(goal)) or (
                target.long_clickable and not target.clickable
            )
            return (
                Action(
                    kind="long_press" if is_lp else "tap",
                    ref=target.ref,
                    node_id=None if target.ref else target.id,
                    duration_ms=800 if is_lp else None,
                ),
                True,
                "tier0_long_press" if is_lp else "tier0_tap",
            )

        # 6. No deterministic match -> fail-closed abstain (signaling Tier-1 escalation)
        return (
            Action(
                kind="abstain",
                category="tier0_unresolved",
                reason="No deterministic Tier-0 AppFunction or ref/label match; escalate to Tier-1 model",
            ),
            False,
            "tier0_unresolved",
        )

    def infer(self, request: InferenceRequest) -> InferenceResult:
        t0 = time.perf_counter()
        serialized = request.ensure_serialized()
        raw_action, matched, route_detail = self.propose_raw_action(request)
        decision: SafetyDecision = self._safety.evaluate(
            raw_action,
            request.observation,
            device_spec=request.device_spec,
        )
        effective_action = decision.effective_action
        raw_text = effective_action.to_json()
        elapsed_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)

        input_tokens = estimate_tokens(request.goal) + estimate_tokens(serialized)
        output_tokens = estimate_tokens(raw_text)

        return InferenceResult(
            action=effective_action,
            raw_text=raw_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            prefill_ms=0.0,
            decode_ms=elapsed_ms,
            total_ms=elapsed_ms,
            backend_name=self.name,
            device_route="tier0_deterministic",
            est_energy_mj=round(elapsed_ms * 0.15, 4),
            thermal_headroom=request.thermal_headroom,
            offline=True,
            mode="deterministic",
            safety_decision=decision,
            telemetry={
                "tier0_matched": matched,
                "route_detail": route_detail,
                "forced_abstain": decision.forced_abstain,
            },
        )
