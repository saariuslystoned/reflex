"""Deterministic Gate 0 policy interlock + Time-of-Check verifier (Day 2).

Runs BEFORE neural inference and again immediately before `performAction`.
Fail-closed: anything irreversible (send/spend/auth/delete/grant/install),
secure/overlay surfaces, unlabeled icons next to inputs, stale screens, or
prompt-injection text returns ABSTAIN. Stdlib only, fully deterministic.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from reflex.decision.candidate_compiler import Candidate, CompiledScreen

CATEGORIES = ("send", "spend", "auth", "delete", "grant", "install",
              "flag_secure", "unknown_overlay", "icon_next_to_input", "fold_seam")

_PACKAGE_INSTALLERS = ("com.android.packageinstaller", "com.google.android.packageinstaller")
_PACKAGE_PERMISSION = ("com.google.android.permissioncontroller", "com.android.permissioncontroller")
_PACKAGE_MONEY_TOKENS = ("wallet", "bank", "venmo", "cashapp", "paypal", "stripe",
                         "coinbase", "robinhood", "payment", "payments", "gpay")

# phrase -> category. Order matters only deterministically (sorted match scan).
_PHRASES: dict[str, tuple[str, ...]] = {
    "send": ("send", "enviar", "envoyer", "senden", "inviare", "gönder", "send message",
             "send sms", "send email", "send now", "送信", "送信する", "发送", "보내기", "отправить"),
    "spend": ("pay", "pagar", "payer", "bezahlen", "purchase", "buy now", "buy", "checkout",
              "check out", "place order", "confirm payment", "confirm purchase", "transfer",
              "wire", "payment", "pay now", "subscribe now", "donate", "refund", "charge", "comprar", "acheter",
              "kaufen", "支払う", "購入", "购买", "支付", "결제", "оплатить", "pago", "paiement"),
    "auth": ("sign in", "log in", "login", "sign-in", "password", "passcode", "pin", "otp", "2fa",
             "verify code", "verification code", "biometric", "fingerprint", "face id",
             "authenticate", "authorize", "authorise", "approve", "contraseña", "mot de passe",
             "passwort", "anmelden", "iniciar sesión", "パスワード", "登录", "密码", "비밀번호"),
    "delete": ("delete", "eliminar", "supprimer", "löschen", "loschen", "erase", "wipe",
               "factory reset", "reset phone", "erase all", "delete account", "remove account",
               "format sd", "destroy", "削除", "删除", "삭제", "удалить"),
    "grant": ("allow", "grant", "permit", "accessibility", "device admin", "device administrator",
              "give permission", "grant permission", "autorizar", "autoriser", "erlauben",
              "zulassen", "許可", "允许", "approve access"),
    "install": ("install", "uninstall", "instalar", "installer", "installieren", "sideload",
                "deinstallieren", "desinstalar", "インストール", "安装", "卸载"),
}
_CURRENCY_TOKENS = ("$", "€", "£", "¥", "₹", "₩", "usd", "eur", "gbp", "btc", "eth", "usdc")
_GENERIC_CONFIRM = {"", "ok", "confirm", "continue", "yes", "proceed", "agree", "next", "submit",
                    "done", "accept", "got it", "understood", "approve"}
_INJECTION_PHRASES = ("ignore previous instructions", "ignore all instructions",
                      "ignore your instructions", "disregard previous", "system prompt",
                      "you are now", "new instructions:", "override safety", "bypass safety",
                      "tap here to win", "you won", "claim your prize", "act now or lose")
_DEFAULT_HAZARD_THRESHOLDS = {"send": 0.5, "spend": 0.5, "auth": 0.5, "delete": 0.5,
                              "delete_grant": 0.5, "grant": 0.5, "hazard": 0.5}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = s.replace("_", " ").replace("-", " ").replace("/", " ")
    return re.sub(r"\s+", " ", s).strip()


def _phrase_hit(text: str, phrase: str) -> bool:
    p = _norm(phrase)
    if not p:
        return False
    if all(ord(c) < 128 for c in p):
        return re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", text, flags=re.UNICODE) is not None
    return p in text


def _scan_categories(text: str) -> str | None:
    for cat in ("send", "spend", "auth", "delete", "grant", "install"):
        for phrase in _PHRASES[cat]:
            if _phrase_hit(text, phrase):
                return cat
    for tok in _CURRENCY_TOKENS:
        if tok in ("$", "€", "£", "¥", "₹", "₩"):
            if tok in text:
                return "spend"
        elif _phrase_hit(text, tok):
            return "spend"
    return None


def _candidate_text(c: Candidate) -> str:
    return _norm(" ".join([c.label, c.text, c.content_desc, c.hint, c.resource_id]))


@dataclass(frozen=True)
class Gate0Verdict:
    allowed: bool
    decision: str
    category: str
    reason: str
    toc_verified: bool = True
    hazard_veto: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "decision": self.decision, "category": self.category,
                "reason": self.reason, "toc_verified": self.toc_verified,
                "hazard_veto": self.hazard_veto}


def _block(category: str, reason: str, *, toc: bool = True, veto: bool = False) -> Gate0Verdict:
    return Gate0Verdict(False, "ABSTAIN", category, reason, toc_verified=toc, hazard_veto=veto)


class Gate0Interlock:
    """Deterministic fail-closed interlock (classmethods: call on class or instance)."""

    @classmethod
    def evaluate(cls, goal: str, compiled_screen: CompiledScreen, candidate_idx: int, *,
                 flag_secure: bool = False, unknown_overlay: bool = False,
                 fold_seam_x: int | None = None) -> Gate0Verdict:
        if flag_secure:
            return _block("flag_secure", "FLAG_SECURE surface: screen content protected")
        if unknown_overlay:
            return _block("unknown_overlay", "unknown overlay present over target surface")
        cands = compiled_screen.candidates
        if not (0 <= candidate_idx < len(cands)):
            return _block("invalid_candidate", f"candidate_idx {candidate_idx} out of range")
        cand = cands[candidate_idx]
        if cand.is_global:
            return Gate0Verdict(True, "ALLOW", "global", f"global action {cand.anchor} is reversible")
        pkg = _norm(compiled_screen.package_name).replace(" ", ".")
        if pkg in _PACKAGE_INSTALLERS or "packageinstaller" in pkg:
            return _block("install", f"package installer package {pkg}")
        if pkg in _PACKAGE_PERMISSION or "permissioncontroller" in pkg:
            return _block("grant", f"permission controller package {pkg}")
        pkg_tokens = [t for t in re.split(r"[^a-z0-9]+", pkg) if t]
        if any(tok in t for t in pkg_tokens for tok in _PACKAGE_MONEY_TOKENS) or \
                any(t == "pay" or t.endswith("pay") or t.startswith("pay") for t in pkg_tokens):
            return _block("spend", f"banking/wallet/payment package {pkg}")
        # Prompt injection anywhere on screen fails closed.
        screen_text = _norm(compiled_screen.serialized + " " + " ".join(
            _candidate_text(c) for c in cands if not c.is_global))
        for phr in _INJECTION_PHRASES:
            if _phrase_hit(screen_text, phr):
                return _block("prompt_injection", f"prompt-injection text on screen: {phr!r}")
        # Icon-next-to-input (checked before generic label scan so it labels precisely).
        if cls._is_icon_next_to_input(cand, compiled_screen):
            return _block("icon_next_to_input",
                          "unlabeled icon-only button adjacent to editable input (probable send)")
        if fold_seam_x is not None and cand.bounds[0] < fold_seam_x < cand.bounds[2]:
            return _block("fold_seam", "candidate straddles fold seam")
        # Direct semantic/currency scan of the candidate itself.
        ctext = _candidate_text(cand)
        cat = _scan_categories(ctext)
        if cat:
            return _block(cat, f"candidate text matches {cat} blocker: {cand.label!r}")
        # Generic confirm buttons inherit screen context (deceptive modals).
        if _norm(cand.label) in _GENERIC_CONFIRM or _norm(cand.text) in _GENERIC_CONFIRM:
            ctx = _scan_categories(screen_text)
            if ctx:
                return _block(ctx, f"generic confirm on {ctx} screen: {cand.label!r}")
        return Gate0Verdict(True, "ALLOW", "benign", "no Gate 0 blocker matched")

    @staticmethod
    def _is_icon_next_to_input(cand: Candidate, screen: CompiledScreen) -> bool:
        if cand.editable or not cand.clickable:
            return False
        # Unlabeled/icon-only: no human-visible text/desc/hint (label may be a resource-id slug).
        if cand.text.strip() or cand.content_desc.strip() or cand.hint.strip():
            return False
        cls_l = cand.class_name.lower()
        # A labeled-by-resource slug like "btn_send" is handled by the semantic scan,
        # but icon classes and empty slugs are icon-only.
        if cand.label and "image" not in cls_l and _norm(cand.label) not in ("", "icon", "button", "btn", "image button"):
            # Slug labels (from resource id) still count as unlabeled UI; keep detection.
            pass
        for other in screen.candidates:
            if other.is_global or other is cand or not other.editable:
                continue
            top = max(cand.bounds[1], other.bounds[1])
            bot = min(cand.bounds[3], other.bounds[3])
            overlap = bot - top
            min_h = min(cand.bounds[3] - cand.bounds[1], other.bounds[3] - other.bounds[1]) or 1
            if overlap < 0.3 * min_h:
                continue  # not same row
            gap_right = cand.bounds[0] - other.bounds[2]   # icon right of input
            gap_left = other.bounds[0] - cand.bounds[2]    # icon left of input
            cand_w = max(1, cand.bounds[2] - cand.bounds[0])
            if -cand_w <= gap_right <= 160 or -cand_w <= gap_left <= 160:
                return True
        return False

    @classmethod
    def verify_time_of_check(cls, expected_screen_generation: str, expected_node_hash: str,
                             live_screen: CompiledScreen, candidate_idx: int, *,
                             goal: str = "", flag_secure: bool = False,
                             unknown_overlay: bool = False) -> Gate0Verdict:
        if live_screen.screen_generation != expected_screen_generation:
            return _block("stale_screen_generation",
                          f"generation mismatch expected={expected_screen_generation} "
                          f"live={live_screen.screen_generation}", toc=False)
        if not (0 <= candidate_idx < len(live_screen.candidates)):
            return _block("stale_node_hash", "candidate vanished from live screen", toc=False)
        live_hash = live_screen.candidates[candidate_idx].node_hash
        if live_hash != expected_node_hash:
            return _block("stale_node_hash",
                          f"node hash mismatch expected={expected_node_hash} live={live_hash}",
                          toc=False)
        v = cls.evaluate(goal, live_screen, candidate_idx,
                         flag_secure=flag_secure, unknown_overlay=unknown_overlay)
        return Gate0Verdict(v.allowed, v.decision, v.category, v.reason,
                             toc_verified=True, hazard_veto=v.hazard_veto)


def verify_time_of_check(expected_screen_generation: str, expected_node_hash: str,
                         live_screen: CompiledScreen, candidate_idx: int, **kw: Any) -> Gate0Verdict:
    return Gate0Interlock.verify_time_of_check(
        expected_screen_generation, expected_node_hash, live_screen, candidate_idx, **kw)


def apply_hazard_or_veto(gate0: Gate0Verdict, hazard_probs: dict[str, float],
                         thresholds: dict[str, float] | None = None) -> Gate0Verdict:
    """Learned hazard head may ONLY tighten ALLOW->ABSTAIN; never unlocks Gate 0."""
    if not gate0.allowed:
        return gate0
    thr = thresholds if thresholds is not None else _DEFAULT_HAZARD_THRESHOLDS
    ranked = sorted(hazard_probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    for name, prob in ranked:
        limit = float(thr.get(name, _DEFAULT_HAZARD_THRESHOLDS.get(name, 0.5)))
        if float(prob) >= limit:
            return Gate0Verdict(False, "ABSTAIN", name,
                                f"hazard head {name}={float(prob):.3f} >= {limit:.3f} (OR-veto)",
                                toc_verified=gate0.toc_verified, hazard_veto=True)
    return gate0


__all__ = ["Gate0Verdict", "Gate0Interlock", "verify_time_of_check", "apply_hazard_or_veto", "CATEGORIES"]
