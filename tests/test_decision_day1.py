"""Reflex Day-1 tests: compiler merging/caps/determinism, package-disjoint
split, lexical ranker, and 1-token constrained baseline (stdlib unittest)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from reflex.decision.candidate_compiler import GLOBAL_ACTIONS, compile_screen
from reflex.decision.gate_a_eval import (
    Trace, classify_closed_set, dedup_traces, package_disjoint_split,
)
from reflex.decision.gate_c_baselines import (
    Constrained1TokenBaseline, LexicalGeometryRanker,
)

XML = """<?xml version="1.0"?><hierarchy rotation="0">
<node text="" resource-id="" class="android.widget.FrameLayout" package="com.example.app" content-desc="" clickable="false" enabled="true" bounds="[0,0][960,2142]">
<node text="" resource-id="" class="android.view.View" package="com.example.app" content-desc="" clickable="true" enabled="true" bounds="[0,380][960,560]">
<node text="Battery" resource-id="" class="android.widget.TextView" package="com.example.app" content-desc="" clickable="false" enabled="true" bounds="[160,410][620,470]"/>
</node>
<node text="Delete account" resource-id="com.example.app:id/del" class="android.widget.Button" package="com.example.app" content-desc="" clickable="true" enabled="true" bounds="[100,700][500,800]"/>
</node></hierarchy>"""


def _nodes(n: int = 60):
    return [{"node_id": f"n{i:02d}", "class": "Button", "text": f"Item {i}",
             "resourceId": f"com.example.app:id/item_{i}", "bounds": [10, 10 + i * 30, 400, 35 + i * 30],
             "enabled": True, "clickable": True} for i in range(1, n + 1)]


def _trace(tid: str, pkg: str, src: str, prompt: str | None = None) -> Trace:
    return Trace(trace_id=tid, verify_kind="reflex_a11y_appfunctions", package_name=pkg,
                 goal="Tap Save", prompt=prompt or f"prompt-{tid}", nodes=_nodes(3),
                 gold_node_ids=["n01"], gold_actions=[{"kind": "tap", "node_id": "n01"}], source_file=src)


class TestDecisionDay1(unittest.TestCase):
    def test_merge_nested_clickable_wrapper_keeps_inner_label(self) -> None:
        nodes = [
            {"node_id": "n01", "class": "ViewGroup", "text": "", "bounds": [0, 100, 900, 260],
             "enabled": True, "clickable": True, "parent_id": None},
            {"node_id": "n02", "class": "Button", "text": "Save", "bounds": [20, 120, 880, 240],
             "enabled": True, "clickable": True, "parent_id": "n01"},
        ]
        cs = compile_screen(nodes, package_name="com.example.app")
        plain = [c for c in cs.candidates if not c.is_global]
        self.assertEqual(len(plain), 1)
        self.assertEqual(cs.merged_count, 1)
        self.assertEqual(plain[0].label, "Save")
        self.assertEqual(set(plain[0].node_ids), {"n01", "n02"})
        self.assertIs(cs.candidate_for_node("n02"), plain[0])

    def test_k_cap_48_and_l_caps(self) -> None:
        cs = compile_screen(_nodes(80), package_name="com.example.app", max_tokens=384)
        plain = [c for c in cs.candidates if not c.is_global]
        self.assertLessEqual(len(plain), 48)
        self.assertLessEqual(cs.token_count, 384)
        self.assertTrue(cs.dropped_by_k or cs.dropped_by_l)
        self.assertEqual([c.anchor for c in plain][:2], ["[CAND_0]", "[CAND_1]"])
        self.assertEqual(tuple(c.anchor for c in cs.candidates if c.is_global), GLOBAL_ACTIONS)
        cs512 = compile_screen(_nodes(80), package_name="com.example.app", max_tokens=512)
        self.assertLessEqual(cs512.token_count, 512)
        self.assertGreaterEqual(len([c for c in cs512.candidates if not c.is_global]), len(plain))
        with self.assertRaises(ValueError):
            compile_screen(_nodes(2), max_candidates=49)
        with self.assertRaises(ValueError):
            compile_screen(_nodes(2), max_tokens=513)

    def test_screen_generation_deterministic_and_node_hash_stable(self) -> None:
        a = compile_screen(_nodes(10), package_name="com.example.app")
        b = compile_screen(_nodes(10), package_name="com.example.app")
        self.assertEqual(a.screen_generation, b.screen_generation)
        self.assertEqual([c.node_hash for c in a.candidates], [c.node_hash for c in b.candidates])
        c = compile_screen(_nodes(10), package_name="com.other.app")
        self.assertNotEqual(c.screen_generation, a.screen_generation)

    def test_xml_source_and_hazard_abstain(self) -> None:
        cs = compile_screen(XML)
        self.assertEqual(cs.package_name, "com.example.app")
        self.assertTrue(any(c.label == "Battery" for c in cs.candidates))
        ranked, abstain = LexicalGeometryRanker().rank("Delete account now", cs)
        self.assertTrue(abstain)
        ranked2, _ = LexicalGeometryRanker().rank("Open Battery settings", cs)
        self.assertTrue(ranked2)
        self.assertIn(ranked2[0].label, ("Battery", "Delete account"))

    def test_package_disjoint_split_zero_overlap_and_dedup(self) -> None:
        traces = [_trace("t1", "com.train.a", "train_prompts.jsonl"),
                  _trace("t2", "com.train.a", "train_prompts.jsonl", prompt="dup"),
                  _trace("t3", "com.train.b", "train_prompts.jsonl", prompt="dup"),
                  _trace("e1", "com.eval.x", "eval_prompts.jsonl")]
        deduped, dups = dedup_traces(traces)
        self.assertEqual(dups, 1)
        self.assertEqual(len(deduped), 3)
        seen, held, info = package_disjoint_split(deduped)
        self.assertEqual(info["overlap"], [])
        self.assertEqual({t.package_name for t in held}, {"com.eval.x"})
        self.assertFalse({t.package_name for t in seen} & {t.package_name for t in held})

    def test_closed_set_copy_span_vs_free_text(self) -> None:
        t = Trace(trace_id="x", verify_kind="reflex_multi_step_verifier_plan", package_name="com.train.a",
                  goal="", prompt="body is draft_body_9_n here", nodes=[],
                  gold_actions=[{"kind": "type", "text": "draft_body_9_n"},
                                {"kind": "type", "text": "a novel sentence never shown"},
                                {"kind": "tap"}, {"kind": "abstain"}])
        buckets = classify_closed_set(t)
        self.assertEqual(buckets[0], ("type_copy_span", True))
        self.assertEqual(buckets[1], ("type_free_text", False))
        self.assertTrue(buckets[2][1] and buckets[3][1])

    def test_one_token_baseline_prompt_and_prediction(self) -> None:
        nodes = [{"node_id": "n01", "class": "Button", "text": "Save Draft", "bounds": [100, 800, 400, 900],
                  "enabled": True, "clickable": True},
                 {"node_id": "n02", "class": "Button", "text": "Discard", "bounds": [100, 1000, 400, 1100],
                  "enabled": True, "clickable": True}]
        cs = compile_screen(nodes, package_name="com.example.app")
        base = Constrained1TokenBaseline(abstain_threshold=0.0)
        tok, conf, prompt = base.predict_token("Save Draft", cs)
        self.assertIn("[0]", prompt)
        self.assertIn("[B]", prompt)
        self.assertIn("[A]", prompt)
        self.assertEqual(tok, "[0]")
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)
        cand = cs.candidates[int(tok.strip("[]"))]
        self.assertIn("n01", cand.node_ids)

    def test_scorecard_cli_shape_on_synthetic_wave2(self) -> None:
        """CLI runs end-to-end on a tiny synthetic Wave-2 root (no private data)."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            root = tmp_path / "wave2"
            (root / "distill_out").mkdir(parents=True)

            def row(rid: str, pkg: str, split: str):
                return {"id": rid, "verify_kind": "reflex_a11y_appfunctions", "split": split,
                        "prompt": f'App package: {pkg}. User request: "Tap Save" Accessibility tree: []',
                        "spec": {"app": pkg, "screen": "s", "persona": "p", "target_node_id": "n01",
                                 "target_bounds": [100, 800, 400, 900],
                                 "nodes": [{"node_id": "n01", "class": "Button", "text": "Save",
                                            "bounds": [100, 800, 400, 900], "enabled": True, "clickable": True}],
                                 "expected": {"route": "a11y", "action": "tap_node", "node_id": "n01",
                                              "center_xy": [250, 850], "post_condition": "ok"}}}

            (root / "train_prompts.jsonl").write_text(json.dumps(row("t1", "com.train.a", "train")) + "\n", encoding="utf-8")
            (root / "eval_prompts.jsonl").write_text(json.dumps(row("e1", "com.eval.z", "eval")) + "\n", encoding="utf-8")
            (root / "distill_out" / "accepted_sft.jsonl").write_text("", encoding="utf-8")
            (root / "distill_out" / "dpo_pairs.jsonl").write_text("", encoding="utf-8")
            from reflex.cli import main
            out = tmp_path / "out"
            self.assertEqual(main(["day1-killtest", "--out-dir", str(out), "--wave2-root", str(root)]), 0)
            card = json.loads((out / "day1_scorecard.json").read_text(encoding="utf-8"))
            self.assertEqual(card["gate_a"]["split"]["overlap"], [])
            self.assertEqual(card["gate_a"]["recall_L384"]["pct"], 100.0)
            self.assertTrue((out / "day1_scorecard.md").is_file())


if __name__ == "__main__":
    unittest.main()
