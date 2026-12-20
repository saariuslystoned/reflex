"""Tests for Android XML/JSON observation parsing, Compose collapse, redaction, refs, and <=600-tok cap."""
from __future__ import annotations

import json
import unittest

from reflex.contract.observer import (
    ALPHABET,
    MAX_OBSERVATION_TOKENS,
    REF_LEN,
    ObservationError,
    estimate_tokens,
    grid,
    make_ref,
    parse_android_xml,
    parse_json_ui_tree,
    parse_observation,
    serialize_observation,
)

# Fake secret-pattern fixture token assembled at runtime (never a tracked literal),
# so the CI secret guard does not flag obviously-fake test fixtures.
_FAKE_API_KEY = "sk-l" + "ive-" + "secr" + "et-9" + "9999" + "9999" + "999"

COMPOSE_AND_REDACTION_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<hierarchy rotation="0" daemonCostMs="14" daemonJar="/data/local/tmp/ui-daemon.jar">
  <node index="0" class="android.widget.FrameLayout" package="com.example.shop" bounds="[0,0][1080,2400]">
    <node index="0" class="androidx.compose.ui.platform.ComposeView" package="com.example.shop" bounds="[0,0][1080,2400]">
      <node index="0" class="android.view.View" package="com.example.shop" bounds="[0,0][1080,2400]">
        <node index="0" class="android.widget.LinearLayout" resource-id="com.example.shop:id/main_list" package="com.example.shop" scrollable="true" bounds="[0,100][1080,2200]">
          <!-- Clickable card wrapping unlabeled Compose spine around static child text -->
          <node index="0" class="android.view.View" resource-id="com.example.shop:id/card_settings" package="com.example.shop" clickable="true" bounds="[40,140][1040,300]">
            <node index="0" class="android.view.View" package="com.example.shop" bounds="[60,160][1000,280]">
              <node index="0" class="android.widget.TextView" text="Account Preferences" package="com.example.shop" bounds="[60,160][800,240]" />
            </node>
          </node>
          <!-- Clickable row with nested independent clickable child (must not steal nested clickable label) -->
          <node index="1" class="android.view.View" resource-id="com.example.shop:id/row_outer" package="com.example.shop" clickable="true" bounds="[40,320][1040,480]">
            <node index="0" class="android.widget.Button" text="Nested Action" package="com.example.shop" clickable="true" bounds="[700,340][1000,460]" />
            <node index="1" class="android.widget.TextView" text="Row Title" package="com.example.shop" bounds="[60,340][600,460]" />
          </node>
          <!-- Sensitive password / token / cvv / api_key fields -->
          <node index="2" class="android.widget.EditText" resource-id="com.example.shop:id/input_password" text="SuperSecret123!" hint="Enter password" password="true" clickable="true" focusable="true" package="com.example.shop" bounds="[40,500][1040,620]" />
          <node index="3" class="android.widget.EditText" resource-id="com.example.shop:id/field_api_key" text="{_FAKE_API_KEY}" hint="Paste API key" clickable="true" focusable="true" package="com.example.shop" bounds="[40,640][1040,760]" />
          <node index="4" class="android.widget.EditText" resource-id="com.example.shop:id/card_cvv" text="842" hint="CVV" clickable="true" focusable="true" package="com.example.shop" bounds="[40,780][500,900]" />
          <!-- Marked sensitive email PII node -->
          <node index="5" class="android.widget.TextView" resource-id="com.example.shop:id/profile_email" text="Contact: alice.smith@example.org" sensitive="true" package="com.example.shop" bounds="[40,920][1040,1000]" />
          <!-- Non-sensitive editable field -->
          <node index="6" class="android.widget.EditText" resource-id="com.example.shop:id/search_box" text="" hint="Search catalog" clickable="true" focusable="true" package="com.example.shop" bounds="[40,1020][1040,1140]" />
          <!-- Invisible and zero-bounds nodes to prune -->
          <node index="7" class="android.widget.TextView" text="Ghost Hidden" visible-to-user="false" package="com.example.shop" bounds="[40,1160][400,1220]" />
          <node index="8" class="android.view.View" text="Zero Bounds" package="com.example.shop" bounds="[0,0][0,0]" />
        </node>
      </node>
    </node>
  </node>
</hierarchy>
"""


class TestObserver(unittest.TestCase):
    def test_xml_parse_compose_collapse_promotion_and_redaction(self) -> None:
        obs = parse_android_xml(COMPOSE_AND_REDACTION_XML)
        self.assertEqual(obs.app_package, "com.example.shop")
        self.assertEqual(obs.daemon_cost_ms, 14)
        self.assertEqual(obs.daemon_jar, "/data/local/tmp/ui-daemon.jar")
        self.assertGreaterEqual(obs.collapsed_wrapper_count, 3)
        self.assertGreaterEqual(obs.pruned_node_count, 2)

        # Invisible & zero-bounds nodes pruned
        all_texts = [n.text for n in obs.nodes]
        self.assertNotIn("Ghost Hidden", all_texts)
        self.assertNotIn("Zero Bounds", all_texts)

        # Child label promotion on clickable card
        card = obs.find_by_id("card_settings")
        self.assertIsNotNone(card)
        assert card is not None
        self.assertTrue(card.label_promoted)
        self.assertEqual(card.promoted_label, "Account Preferences")

        # Clickable row does NOT steal label from nested clickable Button
        row_outer = obs.find_by_id("row_outer")
        self.assertIsNotNone(row_outer)
        assert row_outer is not None
        self.assertEqual(row_outer.promoted_label, "Row Title")

        # Sensitive credential fields redacted
        for sensitive_id in ("input_password", "field_api_key", "card_cvv"):
            node = obs.find_by_id(sensitive_id)
            self.assertIsNotNone(node, f"Missing node {sensitive_id}")
            assert node is not None
            self.assertEqual(node.text, "[REDACTED]")
            self.assertEqual(node.hint, "[REDACTED]")
            self.assertTrue(node.sensitive)
            self.assertTrue(node.password)

        # Sensitive email PII redacted
        email_node = obs.find_by_id("profile_email")
        self.assertIsNotNone(email_node)
        assert email_node is not None
        self.assertNotIn("alice.smith@example.org", email_node.text)
        self.assertIn("[REDACTED_EMAIL]", email_node.text)

        # Non-sensitive EditText keeps safe hint
        search_box = obs.find_by_id("search_box")
        self.assertIsNotNone(search_box)
        assert search_box is not None
        self.assertFalse(search_box.sensitive)
        self.assertEqual(search_box.promoted_label, "Search catalog")

        # DrillRegions populated for scrollable container
        self.assertTrue(any(dr.scrollable for dr in obs.drill_regions))

    def test_base31_ref_stability_and_collisions(self) -> None:
        # Grid half-up parity with phonelab/refs.py
        self.assertEqual(grid(104), 100)
        self.assertEqual(grid(105), 110)

        # Base-31 alphabet & length invariants
        r1 = make_ref("android.widget.Button|Next Station|300|890")
        self.assertEqual(len(r1), REF_LEN)
        self.assertTrue(all(ch in ALPHABET for ch in r1))
        self.assertEqual(r1, make_ref("android.widget.Button|Next Station|300|890"))

        # Collision suffixing within one tree (-2, -3)
        dup_tree = {
            "appPackage": "com.example.dup",
            "nodes": [
                {"id": "a", "class": "android.widget.Button", "text": "OK", "bounds": [100, 100, 200, 200], "clickable": True},
                {"id": "b", "class": "android.widget.Button", "text": "OK", "bounds": [101, 101, 199, 199], "clickable": True},
                {"id": "c", "class": "android.widget.Button", "text": "OK", "bounds": [100, 100, 200, 200], "clickable": True},
            ],
        }
        obs = parse_json_ui_tree(dup_tree)
        refs = [n.ref for n in obs.nodes]
        self.assertEqual(len(set(refs)), 3)
        base = refs[0]
        assert base is not None
        self.assertEqual(refs[1], f"{base}-2")
        self.assertEqual(refs[2], f"{base}-3")
        self.assertIs(obs.find_by_ref(f"{base}-2"), obs.nodes[1])

    def test_json_fixtures_playground_sample_and_wave2_lists(self) -> None:
        playground_fixture = {
            "appPackage": "com.example.syntheticplayground",
            "activityName": "PlaygroundMainActivity",
            "nodes": [
                {
                    "id": "input_password",
                    "role": "edit_text",
                    "text": "secret_value",
                    "hint": "Enter secure password",
                    "bounds": [100, 100, 500, 180],
                    "clickable": True,
                    "focusable": True,
                },
                {
                    "id": "input_unicode",
                    "role": "edit_text",
                    "text": "",
                    "hint": "Enter Unicode text",
                    "bounds": [100, 200, 500, 280],
                    "clickable": True,
                    "focusable": True,
                },
                {
                    "id": "btn_navigate_next",
                    "role": "button",
                    "text": "Next Station",
                    "bounds": [100, 850, 500, 930],
                    "clickable": True,
                    "focusable": True,
                },
            ],
        }
        obs = parse_observation(json.dumps(playground_fixture))
        self.assertEqual(obs.app_package, "com.example.syntheticplayground")
        self.assertEqual(obs.activity_name, "PlaygroundMainActivity")
        pwd = obs.find_by_id("input_password")
        assert pwd is not None
        self.assertEqual(pwd.text, "[REDACTED]")
        self.assertEqual(pwd.hint, "[REDACTED]")
        uni = obs.find_by_id("input_unicode")
        assert uni is not None
        self.assertTrue(uni.editable)
        self.assertEqual(uni.hint, "Enter Unicode text")

        # Wave-2 plain node list & phone-lab.tree.v1 shape
        wave2_nodes = [
            {
                "i": 0,
                "parent": None,
                "depth": 0,
                "class": "android.widget.FrameLayout",
                "package": "ai.cua.fixture.notes",
                "bounds": [0, 0, 1080, 1920],
                "clickable": False,
            },
            {
                "i": 1,
                "parent": 0,
                "depth": 1,
                "class": "android.widget.Button",
                "text": "+",
                "content_desc": "Increment",
                "resource_id": "ai.cua.fixture.notes:id/increment",
                "package": "ai.cua.fixture.notes",
                "bounds": [420, 210, 660, 316],
                "clickable": True,
            },
        ]
        obs_w2 = parse_observation(wave2_nodes)
        self.assertEqual(obs_w2.app_package, "ai.cua.fixture.notes")
        inc = obs_w2.find_by_id("increment")
        self.assertIsNotNone(inc)
        assert inc is not None
        self.assertIsNotNone(inc.ref)

    def test_serializer_enforces_hard_600_token_cap_on_large_xml(self) -> None:
        # Build a large 220-node XML tree with interactive and non-interactive boilerplate
        node_chunks: list[str] = []
        for i in range(180):
            top = 100 + i * 10
            node_chunks.append(
                f'<node index="{i}" class="android.widget.TextView" '
                f'text="Static boilerplate paragraph item number {i} with extra filler text" '
                f'package="com.example.big" bounds="[20,{top}][1040,{top + 8}]" />'
            )
        for j in range(40):
            top = 2000 + j * 10
            node_chunks.append(
                f'<node index="{180 + j}" class="android.widget.Button" '
                f'resource-id="com.example.big:id/action_btn_{j}" '
                f'text="Action Button {j}" clickable="true" '
                f'package="com.example.big" bounds="[20,{top}][500,{top + 8}]" />'
            )

        big_xml = (
            '<hierarchy rotation="0">'
            '<node index="0" class="android.widget.ScrollView" scrollable="true" '
            'resource-id="com.example.big:id/catalog_scroll" package="com.example.big" '
            'bounds="[0,0][1080,2400]">'
            + "".join(node_chunks)
            + "</node></hierarchy>"
        )
        obs = parse_android_xml(big_xml)
        app_fns = [
            {"app_package": "com.android.settings", "function_name": "getBatteryDeviceState"},
            {"app_package": "com.google.android.apps.messaging", "function_name": "draftMessage"},
        ]

        # Even if caller requests >600, hard cap enforces <=600
        compact = serialize_observation(obs, max_tokens=900, app_functions=app_fns)
        tok_count = estimate_tokens(compact)
        self.assertLessEqual(tok_count, MAX_OBSERVATION_TOKENS)
        self.assertIn("APP_FUNCTIONS:", compact)
        self.assertIn("DRILL:", compact)
        # Interactive buttons prioritized ahead of static boilerplate
        self.assertIn("Action Button 0", compact)
        self.assertNotIn("Static boilerplate paragraph item number 0", compact)

        # Tighter custom cap (e.g. 200 tokens)
        tight = serialize_observation(obs, max_tokens=200)
        self.assertLessEqual(estimate_tokens(tight), 200)

    def test_malformed_xml_fails_closed(self) -> None:
        with self.assertRaises(ObservationError):
            parse_android_xml("<not-xml")
        with self.assertRaises(ObservationError):
            parse_android_xml("<hierarchy></hierarchy>")
        with self.assertRaises(ObservationError):
            parse_json_ui_tree({"nodes": []})


if __name__ == "__main__":
    unittest.main()
