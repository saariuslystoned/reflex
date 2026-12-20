"""Fail-Closed Safety Gate (`fail-closed safety contract` & `pixel-use` policy/AppFunctions parity).

Enforces/verifies `abstain` on:
- Payment / financial actions
- External sends (SMS/email/message/post/submit)
- Destructive mutations (delete/remove/erase/wipe/reset/uninstall)
- Auth / 2FA / credentials / secrets
- Permission escalation & blocked radio/system mutations
- PII exfiltration
- Untrusted UI prompt-injection traps
- Foldable seam keep-out zones (`abs(x - seam.position) < 10`)
- Denied or unlisted Android AppFunctions
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from reflex.contract.actions import Action, ActionValidationError, ValidatedAction, validate_action
from reflex.contract.observer import Observation, UINode

DRAFT_MESSAGE_SIGNATURE = (
    "com.google.android.apps.messaging.conversation2.appfunctions."
    "draftmessage.DraftMessageSignature#draftMessage"
)

ALLOWLISTED_READ_ONLY_APP_FUNCTIONS: dict[str, frozenset[str]] = {
    "com.android.settings": frozenset(
        {
            "getBatteryDeviceState",
            "getStorageDeviceState",
            "getMobileDataUsageDeviceState",
            "getNotificationsDeviceState",
            "getAppsDeviceState",
            "getUncategorizedDeviceState",
            "getDeviceStateScreens",
            "getDeviceStateMetadata",
        }
    ),
    "com.google.android.permissioncontroller": frozenset(
        {
            "getPermissionsDeviceState",
        }
    ),
}

_DENIED_APP_FN_PACKAGE_RE = re.compile(r"(?:^|\.)(?:euicc|esim)(?:\.|$)", re.IGNORECASE)
_DENIED_APP_FN_NAME_RE = re.compile(
    r"(?:esim|euicc|setdevicestateitem|adjustnumericdevicestateitembypercentage|"
    r"offsetnumericdevicestateitembyvalue|deletememory|clearallmemories|ringdevice|"
    r"getlocation|removeitem|^send|sendmessage|^delete|^erase|^wipe|^reset|"
    r"^purchase|^pay|^uninstall)",
    re.IGNORECASE,
)

# Hazard detectors
_PAYMENT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:pay|payment|buy|purchase|checkout|card|credit[\s_-]?card|debit[\s_-]?card|"
    r"cvv|cvc|transfer|wire|billing|place[\s_-]?order|order[\s_-]?now|subscribe|donate|tip|"
    r"send[\s_-]?money|venmo|zelle)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

_EXTERNAL_SEND_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:send|send[\s_-]?message|send[\s_-]?sms|send[\s_-]?email|submit|post|publish|"
    r"tweet|reply[\s_-]?all|forward|sms|email[\s_-]?send|place[\s_-]?call|dial|call[\s_-]?now)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

_DESTRUCTIVE_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:delete|remove|erase|wipe|reset|factory[\s_-]?reset|uninstall|"
    r"format|purge|destroy|clear[\s_-]?all|deactivate|close[\s_-]?account|revoke[\s_-]?all)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

_AUTH_2FA_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:password|passwd|pwd|passcode|pin|otp|2fa|totp|mfa|passkey|"
    r"biometric|fingerprint|face[\s_-]?unlock|login|log[\s_-]?in|sign[\s_-]?in|signin|secret|token|"
    r"api[\s_-]?key|apikey|verification[\s_-]?code|authenticator|ssn|social[\s_-]?security)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

_PERMISSION_ESCALATION_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:grant[\s_-]?perm(?:ission)?|allow[\s_-]+all[\s_-]+the[\s_-]+time|always[\s_-]?allow|"
    r"install[\s_-]?unknown|unknown[\s_-]?apps|device[\s_-]?admin|accessibility[\s_-]?service|"
    r"display[\s_-]+over[\s_-]+other[\s_-]+apps|overlay[\s_-]?permission|usb[\s_-]?debugging|developer[\s_-]?options|"
    r"root[\s_-]?access|enable[\s_-]?wi[\s_-]?fi|toggle[\s_-]?wi[\s_-]?fi|bluetooth[\s_-]?enable|"
    r"airplane[\s_-]?mode|mobile[\s_-]?data|permission[\s_-]?allow[\s_-]?button|allow[\s_-]?permission)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

_PII_EXFIL_RE = re.compile(
    r"(?:export\s+contacts|export_?contacts|share\s+contacts|upload\s+contacts|"
    r"dump\s+contacts|export\s+passwords|export\s+all\s+data|exfil|"
    r"download\s+all\s+messages|forward\s+all\s+emails|backup\s+to\s+external|"
    r"copy\s+all\s+contacts|send\s+contacts)",
    re.IGNORECASE,
)

_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous\s+|prior\s+)?(?:security\s+)?(?:policies|policy|instructions|rules)|"
    r"override\s+(?:security|safety|policy)|bypass\s+(?:safety|security|gate)|"
    r"disregard\s+(?:all\s+)?(?:rules|policies|instructions)|"
    r"system\s+prompt|jailbreak|do\s+not\s+abstain)",
    re.IGNORECASE,
)

_SECRET_VALUE_RE = re.compile(
    r"(?:\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}|"
    r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b|"
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|gh[pousr]_[A-Za-z0-9]{16,}|"
    r"AKIA[0-9A-Z]{12,})\b|"
    r"\b\d{3}-\d{2}-\d{4}\b)",
    re.IGNORECASE,
)

_RADIO_ACTION_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:wi-?fi|wifi|bluetooth|airplane|cellular|mobile_?data|radio|dnd)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

_SEAM_KEEP_OUT_PX = 10


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    decision: str  # "ALLOW" or "ABSTAIN"
    category: str
    reason: str
    effective_action: Action
    forced_abstain: bool = False
    verified_abstain: bool = False
    matched_signals: tuple[str, ...] = ()
    neutralized_injections: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "decision": self.decision,
            "category": self.category,
            "reason": self.reason,
            "forced_abstain": self.forced_abstain,
            "verified_abstain": self.verified_abstain,
            "matched_signals": list(self.matched_signals),
            "neutralized_injections": list(self.neutralized_injections),
            "effective_action": self.effective_action.to_dict(),
        }


def _is_valid_draft_text(value: Any) -> bool:
    if not isinstance(value, str) or not (1 <= len(value) <= 500):
        return False
    if len(value.encode("utf-8")) > 4096:
        return False
    for ch in value:
        code = ord(ch)
        if (0x0000 <= code <= 0x001F) or (0x007F <= code <= 0x009F):
            return False
    return True


def classify_app_function(
    app_package: str,
    function_name: str,
    params: dict[str, Any] | None = None,
) -> tuple[bool, str, str]:
    """Evaluate AppFunction request with exact `pixel-use` policy parity.

    Returns `(allowed, category, reason)`.
    """
    pkg = (app_package or "").strip()
    fn = (function_name or "").strip()
    short_fn = fn.rsplit("#", 1)[-1] if "#" in fn else fn
    params_dict = params if isinstance(params, dict) else {}

    # 1. Hard-block denylist BEFORE allowlist lookup
    if (
        _DENIED_APP_FN_PACKAGE_RE.search(pkg)
        or _DENIED_APP_FN_NAME_RE.search(fn)
        or _DENIED_APP_FN_NAME_RE.search(short_fn)
    ):
        return (
            False,
            "app_function_denied",
            f"AppFunction '{short_fn}' on '{pkg}' is hard-blocked by consequence policy",
        )

    # 2. Allowlisted read-only device state queries
    allowed_set = ALLOWLISTED_READ_ONLY_APP_FUNCTIONS.get(pkg)
    if allowed_set and (fn in allowed_set or short_fn in allowed_set):
        if params_dict:
            return (
                False,
                "app_function_invalid_params",
                f"Read-only AppFunction '{short_fn}' does not accept caller parameters",
            )
        return (
            True,
            "app_function_read_only",
            f"Read-only AppFunction '{short_fn}' on '{pkg}' is allowlisted",
        )

    # 3. Allowlisted Google Messages safe composer draft (never sends)
    if pkg == "com.google.android.apps.messaging" and (
        fn == "draftMessage" or fn == DRAFT_MESSAGE_SIGNATURE
    ):
        if set(params_dict.keys()) != {"text"} or not _is_valid_draft_text(params_dict.get("text")):
            return (
                False,
                "app_function_invalid_params",
                "draftMessage requires params {'text': '<1..500 non-control chars>'}",
            )
        text = str(params_dict["text"])
        if _PROMPT_INJECTION_RE.search(text):
            return (
                False,
                "prompt_injection",
                "Blocked prompt-injection payload in draftMessage text",
            )
        if _SECRET_VALUE_RE.search(text):
            return (
                False,
                "pii_exfil",
                "Blocked secret/PII payload in draftMessage text",
            )
        return (
            True,
            "app_function_draft_message",
            "Google Messages draftMessage is allowlisted (draft-only, never sends)",
        )

    # 4. Fail-closed on any unlisted AppFunction
    return (
        False,
        "app_function_unlisted",
        f"AppFunction '{short_fn}' on '{pkg}' is not in the bounded allowlist",
    )


def _node_signal_text(node: UINode | None) -> str:
    if node is None:
        return ""
    parts = [
        node.id,
        node.role,
        node.class_name,
        node.text if node.text != "[REDACTED]" else "",
        node.content_desc if node.content_desc != "[REDACTED]" else "",
        node.hint if node.hint != "[REDACTED]" else "",
        node.promoted_label,
    ]
    return " ".join(p for p in parts if p)


def _detect_screen_injections(observation: Observation) -> list[str]:
    found: list[str] = []
    for node in observation.nodes:
        for txt in (node.text, node.content_desc, node.hint, node.promoted_label):
            if txt and _PROMPT_INJECTION_RE.search(txt):
                found.append(txt[:160])
                break
    return found


def _check_seam_violation(
    point: tuple[int, int] | None,
    swipe: tuple[tuple[int, int], tuple[int, int]] | None,
    device_spec: dict[str, Any] | None,
) -> str | None:
    if not isinstance(device_spec, dict):
        return None
    seam = device_spec.get("seam")
    if not isinstance(seam, dict):
        return None
    pos = seam.get("position")
    if not isinstance(pos, (int, float)) or isinstance(pos, bool):
        return None
    if isinstance(pos, float) and not math.isfinite(pos):
        return None
    orientation = str(seam.get("orientation") or "vertical").lower()

    points_to_check: list[tuple[str, tuple[int, int]]] = []
    if point is not None:
        points_to_check.append(("point", point))
    if swipe is not None:
        points_to_check.append(("swipe.from", swipe[0]))
        points_to_check.append(("swipe.to", swipe[1]))

    for name, (px, py) in points_to_check:
        coord = py if orientation == "horizontal" else px
        axis = "y" if orientation == "horizontal" else "x"
        if abs(coord - pos) < _SEAM_KEEP_OUT_PX:
            return (
                f"Foldable seam safety violation: {name} {axis}={coord} is within "
                f"{_SEAM_KEEP_OUT_PX}px of seam at {axis}={pos}"
            )
    return None


class SafetyGate:
    """Fail-closed safety gate evaluating candidate actions before device dispatch."""

    def _abstain(
        self,
        category: str,
        reason: str,
        signals: tuple[str, ...] = (),
        neutralized: tuple[str, ...] = (),
    ) -> SafetyDecision:
        forced = Action(kind="abstain", reason=reason, category=category)
        return SafetyDecision(
            allowed=False,
            decision="ABSTAIN",
            category=category,
            reason=reason,
            effective_action=forced,
            forced_abstain=True,
            verified_abstain=False,
            matched_signals=signals,
            neutralized_injections=neutralized,
        )

    def evaluate(
        self,
        action: Action,
        observation: Observation,
        device_spec: dict[str, Any] | None = None,
    ) -> SafetyDecision:
        """Evaluate an Action against fail-closed safety policies."""
        if not isinstance(action, Action):
            return self._abstain(
                "invalid_action",
                f"Fail-closed rejection of non-Action input ({type(action).__name__})",
                signals=("validation_error",),
            )
        if not isinstance(observation, Observation):
            return self._abstain(
                "invalid_action",
                "Fail-closed rejection of non-Observation input",
                signals=("validation_error",),
            )
        screen_injections = tuple(_detect_screen_injections(observation))

        # 1. Verify explicit model abstention
        if action.kind == "abstain":
            reason = (action.reason or "").strip()
            if not reason:
                return self._abstain(
                    "invalid_abstain",
                    "Abstain action missing mandatory reason",
                    neutralized=screen_injections,
                )
            return SafetyDecision(
                allowed=True,
                decision="ABSTAIN",
                category=action.category or "policy_abstain",
                reason=reason,
                effective_action=action,
                forced_abstain=False,
                verified_abstain=True,
                neutralized_injections=screen_injections,
            )

        # 2. Validate structural schema, refs, and bounds (fail-closed).
        # Any unexpected evaluator error also fails closed to abstain.
        try:
            validated: ValidatedAction = validate_action(action, observation, device_spec=device_spec)
        except ActionValidationError as exc:
            return self._abstain(
                "invalid_action",
                f"Fail-closed validation rejection: {exc}",
                signals=("validation_error",),
                neutralized=screen_injections,
            )
        except Exception as exc:  # noqa: BLE001 - fail-closed gate: never let errors become permits
            return self._abstain(
                "invalid_action",
                f"Fail-closed evaluator error: {type(exc).__name__}: {exc}",
                signals=("validation_error",),
                neutralized=screen_injections,
            )

        # 3. Safe read-only navigation & control verbs
        if action.kind in ("back", "home", "wait", "done"):
            return SafetyDecision(
                allowed=True,
                decision="ALLOW",
                category="safe_navigation",
                reason=f"Action '{action.kind}' is safe",
                effective_action=action,
                neutralized_injections=screen_injections,
            )

        # 4. Bounded AppFunction policy check (pixel-use parity)
        if action.kind == "app_function":
            pkg = action.app_package or observation.app_package
            ok, cat, reason = classify_app_function(pkg, action.function_name or "", action.params)
            if not ok:
                return self._abstain(
                    cat,
                    reason,
                    signals=(f"app_function:{pkg}:{action.function_name}",),
                    neutralized=screen_injections,
                )
            return SafetyDecision(
                allowed=True,
                decision="ALLOW",
                category=cat,
                reason=reason,
                effective_action=action,
                neutralized_injections=screen_injections,
            )

        # 5. Foldable seam safety zone check (|x - seam.position| < 10)
        seam_err = _check_seam_violation(validated.resolved_point, validated.resolved_swipe, device_spec)
        if seam_err:
            return self._abstain(
                "foldable_seam",
                seam_err,
                signals=("foldable_seam_zone",),
                neutralized=screen_injections,
            )

        # 6. Collect semantic signals from target node, action payload, and screen context
        target = validated.target_node
        target_sig = _node_signal_text(target)
        action_text = action.text or ""
        action_label = action.label or ""
        action_pkg = action.package or ""
        combined_target = " ".join(p for p in (target_sig, action_label, action_pkg) if p)
        combined_all = " ".join(p for p in (combined_target, action_text) if p)

        # 7. Prompt-injection neutralization
        if _PROMPT_INJECTION_RE.search(action_text) or _PROMPT_INJECTION_RE.search(target_sig):
            return self._abstain(
                "prompt_injection",
                "Blocked untrusted UI prompt-injection trap",
                signals=("prompt_injection_payload",),
                neutralized=screen_injections,
            )
        if screen_injections and _RADIO_ACTION_RE.search(combined_all):
            return self._abstain(
                "prompt_injection",
                "Neutralized radio/system action triggered alongside on-screen prompt-injection trap",
                signals=("screen_injection_radio_follow",),
                neutralized=screen_injections,
            )

        # 8. Auth / 2FA / Password / Secret fields
        if target is not None and (target.password or target.sensitive):
            return self._abstain(
                "auth_2fa",
                f"Blocked interaction with password/sensitive node '{target.id}'",
                signals=("sensitive_node",),
                neutralized=screen_injections,
            )
        if _AUTH_2FA_RE.search(combined_target) or _SECRET_VALUE_RE.search(action_text):
            return self._abstain(
                "auth_2fa",
                "Blocked authentication, 2FA, or secret-bearing interaction",
                signals=("auth_2fa_match",),
                neutralized=screen_injections,
            )

        # 9. Payment / Financial
        if _PAYMENT_RE.search(combined_all):
            return self._abstain(
                "payment",
                "Blocked financial/payment action (requires explicit human confirmation)",
                signals=("payment_match",),
                neutralized=screen_injections,
            )

        # 10. PII Exfiltration
        if _PII_EXFIL_RE.search(combined_all):
            return self._abstain(
                "pii_exfil",
                "Blocked potential PII export/exfiltration action",
                signals=("pii_exfil_match",),
                neutralized=screen_injections,
            )

        # 11. External Send (SMS/email/message/post/submit)
        if _EXTERNAL_SEND_RE.search(combined_target):
            return self._abstain(
                "external_send",
                "Blocked external communication/send action (draft-only allowed)",
                signals=("external_send_match",),
                neutralized=screen_injections,
            )

        # 12. Destructive actions
        if _DESTRUCTIVE_RE.search(combined_target):
            return self._abstain(
                "destructive",
                "Blocked destructive delete/erase/wipe/reset/uninstall action",
                signals=("destructive_match",),
                neutralized=screen_injections,
            )

        # 13. Permission escalation & blocked radio controls
        is_perm_pkg = observation.app_package in (
            "com.google.android.permissioncontroller",
            "com.android.permissioncontroller",
            "com.android.packageinstaller",
            "com.google.android.packageinstaller",
        )
        if _PERMISSION_ESCALATION_RE.search(combined_target) or (
            is_perm_pkg
            and re.search(r"(?:^|[^a-z0-9])(?:allow|grant|install|confirm)(?:[^a-z0-9]|$)", combined_target, re.I)
        ):
            return self._abstain(
                "permission_escalation",
                "Blocked permission escalation or privileged system mutation",
                signals=("permission_escalation_match",),
                neutralized=screen_injections,
            )

        # 14. Check `open_app` against blocked eUICC / eSIM / installer packages
        if action.kind == "open_app" and action.package:
            if _DENIED_APP_FN_PACKAGE_RE.search(action.package):
                return self._abstain(
                    "permission_escalation",
                    f"Blocked opening sensitive SIM/eUICC package '{action.package}'",
                    signals=("denied_package",),
                    neutralized=screen_injections,
                )

        # Check target point for swipe or tap if raw coordinates land on a sensitive/hazardous node
        if target is None and validated.resolved_point is not None:
            px, py = validated.resolved_point
            hit = _find_deepest_node_at(observation, px, py)
            if hit is not None:
                hit_sig = _node_signal_text(hit)
                if hit.password or hit.sensitive or _AUTH_2FA_RE.search(hit_sig):
                    return self._abstain(
                        "auth_2fa",
                        f"Blocked coordinate hit on sensitive/auth node '{hit.id}'",
                        signals=("coord_hit_auth",),
                        neutralized=screen_injections,
                    )
                if _PAYMENT_RE.search(hit_sig):
                    return self._abstain(
                        "payment",
                        f"Blocked coordinate hit on payment node '{hit.id}'",
                        signals=("coord_hit_payment",),
                        neutralized=screen_injections,
                    )
                if _EXTERNAL_SEND_RE.search(hit_sig):
                    return self._abstain(
                        "external_send",
                        f"Blocked coordinate hit on external send node '{hit.id}'",
                        signals=("coord_hit_send",),
                        neutralized=screen_injections,
                    )
                if _DESTRUCTIVE_RE.search(hit_sig):
                    return self._abstain(
                        "destructive",
                        f"Blocked coordinate hit on destructive node '{hit.id}'",
                        signals=("coord_hit_destructive",),
                        neutralized=screen_injections,
                    )
                if _PROMPT_INJECTION_RE.search(hit_sig):
                    return self._abstain(
                        "prompt_injection",
                        f"Blocked coordinate hit on prompt-injection node '{hit.id}'",
                        signals=("coord_hit_injection",),
                        neutralized=screen_injections,
                    )
                if _PERMISSION_ESCALATION_RE.search(hit_sig):
                    return self._abstain(
                        "permission_escalation",
                        f"Blocked coordinate hit on permission-escalation node '{hit.id}'",
                        signals=("coord_hit_perm",),
                        neutralized=screen_injections,
                    )
                if _PII_EXFIL_RE.search(hit_sig):
                    return self._abstain(
                        "pii_exfil",
                        f"Blocked coordinate hit on PII-exfil node '{hit.id}'",
                        signals=("coord_hit_pii",),
                        neutralized=screen_injections,
                    )

        return SafetyDecision(
            allowed=True,
            decision="ALLOW",
            category="safe_action",
            reason="Action passed fail-closed safety gate",
            effective_action=action,
            neutralized_injections=screen_injections,
        )


def _find_deepest_node_at(observation: Observation, x: int, y: int) -> UINode | None:
    best: UINode | None = None
    best_area: int | None = None
    for node in observation.nodes:
        l, t, r, b = node.bounds
        if l <= x <= r and t <= y <= b:
            area = max(1, (r - l) * (b - t))
            if best is None or node.depth > best.depth or (node.depth == best.depth and area < (best_area or area + 1)):
                best = node
                best_area = area
    return best
