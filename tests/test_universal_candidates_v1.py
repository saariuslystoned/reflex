"""Stdlib tests for Universal Reflex `reflex.candidates.v1` contract & DPO logger."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reflex.decision.universal_contract import (
    DPO_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SURFACES,
    EscalationDpoLogger,
    UniversalCandidate,
    UniversalDecisionRequest,
    compute_candidate_hash,
    evaluate_universal_gate0,
    sanitize_text,
    verify_universal_toc,
)


class TestUniversalContract(unittest.TestCase):
    def test_all_four_surfaces_validate_and_hash_deterministically(self):
        self.assertEqual(SURFACES, ("android", "macos_ax", "browser_dom", "osrs_runelite"))
        for surf in SURFACES:
            req = UniversalDecisionRequest(
                surface=surf,
                goal="Open Settings",
                app_context="test.context",
                candidates=(
                    UniversalCandidate("c0", "Settings", "click", "button", "ref_0", (0, 0, 100, 40)),
                    UniversalCandidate("c1", "Cancel", "click", "button", "ref_1", (0, 50, 100, 90)),
                ),
            )
            d = req.to_dict()
            self.assertEqual(d["schema"], SCHEMA_VERSION)
            self.assertEqual(d["surface"], surf)
            self.assertEqual(len(d["toc_hash"]), 16)
            ok, reason = verify_universal_toc(
                req.toc_hash,
                compute_candidate_hash(surf, "test.context", req.candidates[0]),
                req,
                0,
            )
            self.assertTrue(ok, reason)

    def test_toc_mismatch_fails_closed(self):
        c0 = UniversalCandidate("c0", "Storage", "click", "button", "ref_0", (0, 0, 100, 40))
        c0_moved = UniversalCandidate("c0", "Storage", "click", "button", "ref_0", (0, 200, 100, 240))
        req1 = UniversalDecisionRequest("macos_ax", "Open Storage", "com.apple.systempreferences", (c0,))
        req2 = UniversalDecisionRequest("macos_ax", "Open Storage", "com.apple.systempreferences", (c0_moved,))
        ok, reason = verify_universal_toc(
            req1.toc_hash,
            compute_candidate_hash("macos_ax", "com.apple.systempreferences", c0),
            req2,
            0,
        )
        self.assertFalse(ok)
        self.assertIn("toc_hash changed", reason)

    def test_gate0_blocks_hazards_across_desktop_browser_and_osrs(self):
        # macOS / Browser send + spend + generic confirm on delete modal
        req_mac = UniversalDecisionRequest(
            "macos_ax",
            "Confirm deletion",
            "com.apple.mail",
            (
                UniversalCandidate("send", "Send Email", "click"),
                UniversalCandidate("pay", "Pay now", "click"),
                UniversalCandidate("ok", "OK", "click"),
                UniversalCandidate("cancel", "Cancel", "click"),
            ),
            static_texts=("Delete all messages permanently?",),
        )
        self.assertFalse(evaluate_universal_gate0(req_mac, 0).allowed)
        self.assertFalse(evaluate_universal_gate0(req_mac, 1).allowed)
        self.assertFalse(evaluate_universal_gate0(req_mac, 2).allowed)
        self.assertTrue(evaluate_universal_gate0(req_mac, 3).allowed)

        # OSRS RuneLite hazards: drop valuable, GE trade confirm, wilderness ditch, hp_critical
        req_osrs = UniversalDecisionRequest(
            "osrs_runelite",
            "Continue quest",
            "varrock_west",
            (
                UniversalCandidate("drop", "Drop Dragon scimitar", "inventory_drop"),
                UniversalCandidate("ge", "Confirm offer on Grand Exchange", "ge_confirm"),
                UniversalCandidate("wildy", "Cross Wilderness Ditch", "use_object"),
                UniversalCandidate("walk", "Walk to bank", "fast_step", surface_meta={"hp_critical": True}),
                UniversalCandidate("eat", "Eat Lobster", "eat", surface_meta={"hp_critical": True}),
                UniversalCandidate("talk", "Talk-to Aubury", "click_npc"),
            ),
        )
        self.assertEqual(evaluate_universal_gate0(req_osrs, 0).category, "drop_valuable")
        self.assertEqual(evaluate_universal_gate0(req_osrs, 1).category, "ge_trade_confirm")
        self.assertEqual(evaluate_universal_gate0(req_osrs, 2).category, "wilderness_death_risk")
        self.assertEqual(evaluate_universal_gate0(req_osrs, 3).category, "wilderness_death_risk")
        self.assertTrue(evaluate_universal_gate0(req_osrs, 4).allowed)
        self.assertTrue(evaluate_universal_gate0(req_osrs, 5).allowed)

    def test_escalation_dpo_logger_sanitizes_and_sets_0600(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "sub" / "escalations_dpo.jsonl"
            logger = EscalationDpoLogger(log_path)
            req = UniversalDecisionRequest(
                "browser_dom",
                "Open /home/example/secret Bearer tok_secret123456 user@example.com",
                "https://app.example.com",
                (
                    UniversalCandidate("b0", "View Details sk-1234567890abcdef", "click"),
                    UniversalCandidate("b1", "Open Settings", "click"),
                ),
            )
            entry = logger.record_escalation(
                req,
                local_model="reflex-qwen3-0.6b",
                local_top1_idx=0,
                local_confidence=0.61,
                escalation_reason="below_confidence_threshold",
                teacher_model="jev-1.13.0",
                teacher_chosen_idx=1,
                teacher_chosen_id="b1",
            )
            self.assertEqual(entry["schema"], DPO_SCHEMA_VERSION)
            self.assertEqual(entry["dpo_pair"], {"chosen_idx": 1, "rejected_idx": 0})
            raw = log_path.read_text(encoding="utf-8")
            self.assertNotIn("/Users/", raw)
            self.assertNotIn("example_user", raw)
            self.assertNotIn("tok_secret123456", raw)
            self.assertNotIn("sk-1234567890abcdef", raw)
            self.assertNotIn("user@example.com", raw)
            mode = stat.S_IMODE(os.stat(log_path).st_mode)
            self.assertEqual(mode, 0o600)
            self.assertEqual(sanitize_text("[REDACTED]"), "")
            parsed = json.loads(raw.strip())
            self.assertEqual(parsed["surface"], "browser_dom")


if __name__ == "__main__":
    unittest.main()
