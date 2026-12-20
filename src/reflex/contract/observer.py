"""Unified Android XML & JSON UI-tree observer with base-31 refs and <=600 token serializer.

Reuses and unifies:
- `pixel-use` (`hierarchy-parser.ts`): `<hierarchy>` XML parsing (`daemonCostMs`/`daemonJar`),
  Jetpack Compose single-child wrapper spine collapse, child-label promotion, sensitive redaction,
  and `drillRegions` summarization.
- `phone-lab` (`phonelab/refs.py`): content-stable base-31 6-char `ref` IDs with 10 px grid
  quantization and `-2`/`-3` collision suffixing.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

# phone-lab ref constants (exact parity with phonelab/refs.py)
GRID = 10
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # 31 symbols, no 0/o/1/l/i
REF_LEN = 6

MAX_OBSERVATION_TOKENS = 600
MAX_XML_NODES = 2000
# Hard limits for untrusted device input: total byte size and tree depth.
# Device UI trees are far below these; anything larger is corrupt or hostile.
MAX_INPUT_BYTES = 4_000_000
MAX_TREE_DEPTH = 100

_BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Matches pixel-use sensitive field markers (snake_case, camelCase, and free text)
_SENSITIVE_MARKER_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:password|passwd|pwd|passcode|token|secret|api_?key|ssn|"
    r"pin|credit_?card|cvv|card_?number|auth)(?:[^a-z0-9]|$)|"
    r"(?:password|passwd|apikey|creditcard|cardnumber)",
    re.IGNORECASE,
)

_SYSTEM_PACKAGES = frozenset(
    {
        "com.android.systemui",
        "com.google.android.inputmethod.latin",
        "android",
        "com.android.inputmethod",
        "com.android.systemui.overlay",
    }
)


class ObservationError(ValueError):
    """Raised when an accessibility XML or JSON UI tree cannot be parsed."""


@dataclass
class UINode:
    index: int
    parent_index: int | None
    depth: int
    id: str
    role: str
    class_name: str
    text: str
    content_desc: str = ""
    hint: str = ""
    promoted_label: str = ""
    label_promoted: bool = False
    package_name: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    clickable: bool = False
    long_clickable: bool = False
    focusable: bool = False
    focused: bool = False
    enabled: bool = True
    password: bool = False
    sensitive: bool = False
    scrollable: bool = False
    checkable: bool = False
    checked: bool = False
    selected: bool = False
    editable: bool = False
    visible: bool = True
    child_indices: list[int] = field(default_factory=list)
    ref: str | None = None

    @property
    def is_actionable(self) -> bool:
        return bool(
            self.clickable
            or self.long_clickable
            or self.editable
            or self.checkable
            or self.scrollable
        )

    @property
    def display_label(self) -> str:
        """Primary human-readable non-redacted label for compact prompts and matching."""
        for candidate in (self.text, self.content_desc, self.promoted_label, self.hint):
            val = (candidate or "").strip()
            if val and val != "[REDACTED]":
                return val
        if self.text == "[REDACTED]" or self.hint == "[REDACTED]":
            return "[REDACTED]"
        short_id = _short_resource_name(self.id)
        if short_id and not short_id.startswith("node_"):
            return short_id
        return ""

    @property
    def center(self) -> tuple[int, int]:
        return centre(self.bounds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "parent_index": self.parent_index,
            "depth": self.depth,
            "ref": self.ref,
            "id": self.id,
            "role": self.role,
            "class_name": self.class_name,
            "text": self.text,
            "content_desc": self.content_desc,
            "hint": self.hint,
            "promoted_label": self.promoted_label,
            "label_promoted": self.label_promoted,
            "package_name": self.package_name,
            "bounds": list(self.bounds),
            "clickable": self.clickable,
            "long_clickable": self.long_clickable,
            "focusable": self.focusable,
            "focused": self.focused,
            "enabled": self.enabled,
            "password": self.password,
            "sensitive": self.sensitive,
            "scrollable": self.scrollable,
            "checkable": self.checkable,
            "checked": self.checked,
            "selected": self.selected,
            "editable": self.editable,
            "visible": self.visible,
        }


@dataclass(frozen=True)
class DrillRegion:
    candidate_id: str
    region: str
    root_node_index: int
    class_name: str
    bounds: tuple[int, int, int, int]
    scrollable: bool
    child_count: int
    actionable_count: int
    sample_labels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "region": self.region,
            "root_node_index": self.root_node_index,
            "class_name": self.class_name,
            "bounds": list(self.bounds),
            "scrollable": self.scrollable,
            "child_count": self.child_count,
            "actionable_count": self.actionable_count,
            "sample_labels": list(self.sample_labels),
        }


@dataclass
class Observation:
    app_package: str
    activity_name: str
    snapshot_id: str
    nodes: list[UINode]
    refs: dict[str, int] = field(default_factory=dict)
    drill_regions: list[DrillRegion] = field(default_factory=list)
    static_texts: list[str] = field(default_factory=list)
    screen_width: int = 1080
    screen_height: int = 2400
    daemon_cost_ms: int | None = None
    daemon_jar: str | None = None
    collapsed_wrapper_count: int = 0
    pruned_node_count: int = 0
    source_format: str = "xml"
    app_functions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def screen_size(self) -> tuple[int, int]:
        return (self.screen_width, self.screen_height)

    def find_by_ref(self, ref: str) -> UINode | None:
        idx = self.refs.get(ref)
        if idx is not None and 0 <= idx < len(self.nodes):
            return self.nodes[idx]
        for node in self.nodes:
            if node.ref == ref:
                return node
        return None

    def find_by_id(self, node_id: str) -> UINode | None:
        if not node_id:
            return None
        for node in self.nodes:
            if node.id == node_id or _short_resource_name(node.id) == node_id:
                return node
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_package": self.app_package,
            "activity_name": self.activity_name,
            "snapshot_id": self.snapshot_id,
            "screen_size": [self.screen_width, self.screen_height],
            "daemon_cost_ms": self.daemon_cost_ms,
            "daemon_jar": self.daemon_jar,
            "collapsed_wrapper_count": self.collapsed_wrapper_count,
            "pruned_node_count": self.pruned_node_count,
            "source_format": self.source_format,
            "refs": dict(self.refs),
            "drill_regions": [dr.to_dict() for dr in self.drill_regions],
            "static_texts": list(self.static_texts),
            "nodes": [n.to_dict() for n in self.nodes],
        }


# ---------------------------------------------------------------------------
# phone-lab compatible content-stable base-31 ref helpers
# ---------------------------------------------------------------------------


def centre(bounds: tuple[int, int, int, int] | list[int]) -> tuple[int, int]:
    cx = (bounds[0] + bounds[2]) // 2
    cy = (bounds[1] + bounds[3]) // 2
    return (cx, cy)


def tap_point(node: UINode) -> tuple[int, int]:
    """Return center point clamped inside the node's bounding box."""
    l, t, r, b = node.bounds
    cx, cy = centre(node.bounds)
    min_x, max_x = min(l, r), max(l, r)
    min_y, max_y = min(t, b), max(t, b)
    return (max(min_x, min(cx, max_x)), max(min_y, min(cy, max_y)))


def grid(value: int, step: int = GRID) -> int:
    """Round to nearest multiple of `step`, half up (exact phonelab/refs.py parity)."""
    return int(math.floor(value / step + 0.5)) * step


def _ref_label_of(node: UINode) -> str:
    if node.text and node.text != "[REDACTED]":
        return node.text
    if node.content_desc and node.content_desc != "[REDACTED]":
        return node.content_desc
    if node.promoted_label and node.promoted_label != "[REDACTED]":
        return node.promoted_label
    if node.id:
        if "/" in node.id:
            return node.id.split("/", 1)[1]
        if not node.id.startswith("node_"):
            return node.id
    return ""


def ref_key(node: UINode | dict[str, Any]) -> str:
    if isinstance(node, UINode):
        cls = node.class_name or node.role or ""
        lbl = _ref_label_of(node)
        cx, cy = centre(node.bounds)
    else:
        cls = str(node.get("class") or node.get("class_name") or node.get("role") or "")
        text = node.get("text")
        desc = node.get("desc") or node.get("content_desc")
        nid = node.get("id") or node.get("resource_id") or ""
        if text and text != "[REDACTED]":
            lbl = str(text)
        elif desc and desc != "[REDACTED]":
            lbl = str(desc)
        elif "/" in str(nid):
            lbl = str(nid).split("/", 1)[1]
        else:
            lbl = ""
        bounds = node.get("bounds", (0, 0, 0, 0))
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            raise ObservationError("ref_key bounds must be a 4-element coordinate sequence")
        bounds = tuple(_coerce_int(v, "bounds") for v in bounds)
        cx, cy = centre(bounds)
    return f"{cls}|{lbl}|{grid(cx)}|{grid(cy)}"


def make_ref(key: str) -> str:
    """sha256(key) -> integer -> base-31 digits from ALPHABET, first REF_LEN symbols."""
    n = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")
    if n == 0:
        return ALPHABET[0] * REF_LEN
    digits: list[str] = []
    base = len(ALPHABET)
    while n:
        digits.append(ALPHABET[n % base])
        n //= base
    ref = "".join(reversed(digits))
    return ref[:REF_LEN].ljust(REF_LEN, ALPHABET[0])


def _is_interesting(node: UINode) -> bool:
    if not node.visible:
        return False
    l, t, r, b = node.bounds
    if r <= l or b <= t:
        return False
    return bool(
        node.clickable
        or node.long_clickable
        or node.editable
        or node.checkable
        or node.focusable
        or node.scrollable
        or _ref_label_of(node)
        or (node.id and not node.id.startswith("node_"))
    )


def _assign_refs(nodes: list[UINode]) -> dict[str, int]:
    seen: dict[str, int] = {}
    refs_map: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        if _is_interesting(node):
            base = make_ref(ref_key(node))
            count = seen.get(base, 0) + 1
            seen[base] = count
            ref = base if count == 1 else f"{base}-{count}"
            node.ref = ref
            refs_map[ref] = idx
        else:
            node.ref = None
    return refs_map


# ---------------------------------------------------------------------------
# Sensitive marker & redaction helpers
# ---------------------------------------------------------------------------


def _short_class_name(cls: str) -> str:
    if not cls:
        return "View"
    dot = cls.rfind(".")
    return cls[dot + 1 :] if dot >= 0 else cls


def _short_resource_name(res_id: str) -> str:
    if not res_id:
        return ""
    sep = res_id.find(":id/")
    if sep >= 0:
        return res_id[sep + 4 :]
    slash = res_id.find("/")
    if slash >= 0:
        return res_id[slash + 1 :]
    return res_id


def _slugify_region(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:28]
    return cleaned or "region"


def _infer_role(cls: str, explicit_role: str = "") -> str:
    if explicit_role:
        r = explicit_role.strip().lower().replace("-", "_")
        if r in {"textfield", "text_field", "edittext", "edit_text"}:
            return "edit_text"
        if r in {"scrollview", "scroll_view", "recyclerview", "recycler_view", "listview", "list_view"}:
            return "scroll_view"
        if r in {"textview", "text_view"}:
            return "text_view"
        if r in {"imageview", "image_view"}:
            return "image_view"
        return r
    c = cls or ""
    if "EditText" in c:
        return "edit_text"
    if "Button" in c:
        return "button"
    if "CheckBox" in c:
        return "checkbox"
    if "Switch" in c:
        return "switch"
    if "TextView" in c:
        return "text_view"
    if "ImageView" in c:
        return "image_view"
    if "WebView" in c:
        return "web_view"
    if any(k in c for k in ("ScrollView", "RecyclerView", "ListView", "LazyColumn")):
        return "scroll_view"
    return "view"


def _has_sensitive_credential_marker(
    *,
    password: bool,
    class_name: str,
    res_id: str,
    hint: str,
    content_desc: str,
    text: str,
    editable: bool,
) -> bool:
    if password or "password" in (class_name or "").lower():
        return True
    for field_val in (res_id, hint, content_desc):
        if field_val and _SENSITIVE_MARKER_RE.search(field_val):
            return True
    if not editable and text and _SENSITIVE_MARKER_RE.search(text):
        return True
    return False


def _redact_emails(value: str) -> str:
    if not value:
        return value
    return _EMAIL_RE.sub("[REDACTED_EMAIL]", value)


# ---------------------------------------------------------------------------
# Internal tree representation for XML pruning, Compose collapse, promotion
# ---------------------------------------------------------------------------


@dataclass
class _RawNode:
    res_id: str
    cls: str
    role: str
    raw_text: str
    raw_content_desc: str
    raw_hint: str
    pkg: str
    bounds: tuple[int, int, int, int]
    clickable: bool
    long_clickable: bool
    focusable: bool
    focused: bool
    enabled: bool
    password: bool
    sensitive: bool
    scrollable: bool
    checkable: bool
    checked: bool
    selected: bool
    editable: bool
    visible: bool
    children: list[_RawNode] = field(default_factory=list)

    @property
    def has_valid_bounds(self) -> bool:
        l, t, r, b = self.bounds
        return r > l and b > t

    @property
    def is_structural_wrapper(self) -> bool:
        if (
            self.clickable
            or self.long_clickable
            or self.editable
            or self.scrollable
            or self.checkable
            or self.focused
            or self.password
            or self.sensitive
        ):
            return False
        if self.raw_text.strip() or self.raw_content_desc.strip() or self.raw_hint.strip():
            return False
        return True


def _coerce_int(value: Any, field_name: str) -> int:
    """Coerce a JSON/XML numeric field to int, failing closed with `ObservationError`."""
    if isinstance(value, bool):
        raise ObservationError(f"Field '{field_name}' must be an integer, got boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ObservationError(f"Field '{field_name}' must be finite, got {value!r}")
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        body = s[1:] if s[:1] in ("+", "-") else s
        if body.isdigit():
            return int(s)
    raise ObservationError(f"Field '{field_name}' must be an integer, got {type(value).__name__}")


def _parse_bounds(raw: str) -> tuple[int, int, int, int]:
    m = _BOUNDS_RE.search(raw or "")
    if not m:
        return (0, 0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))


def _prune_invisible(node: _RawNode, counters: dict[str, int]) -> list[_RawNode]:
    """Prune invisible or zero-bounds leaves; lift visible children if wrapper is invisible."""
    kept_children: list[_RawNode] = []
    for child in node.children:
        kept_children.extend(_prune_invisible(child, counters))
    node.children = kept_children

    is_visible = node.visible and node.has_valid_bounds
    if not is_visible:
        counters["pruned"] += 1
        return kept_children
    return [node]


def _collapse_compose_wrappers(node: _RawNode, counters: dict[str, int]) -> _RawNode:
    """Collapse Jetpack Compose single-child non-interactive unlabeled wrapper spines."""
    node.children = [_collapse_compose_wrappers(c, counters) for c in node.children]
    while node.is_structural_wrapper and len(node.children) == 1:
        counters["collapsed"] += 1
        node = node.children[0]
    return node


def _has_sensitive_descendant(node: _RawNode, rel_depth: int = 0, max_depth: int = 3) -> bool:
    if rel_depth > max_depth:
        return False
    for child in node.children:
        if child.clickable or child.editable or child.checkable:
            continue
        if child.sensitive or _has_sensitive_credential_marker(
            password=child.password,
            class_name=child.cls,
            res_id=child.res_id,
            hint=child.raw_hint,
            content_desc=child.raw_content_desc,
            text=child.raw_text,
            editable=child.editable,
        ):
            return True
        if _has_sensitive_descendant(child, rel_depth + 1, max_depth):
            return True
    return False


def _collect_promoted_labels(root: _RawNode, max_depth: int = 4) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()

    def visit(cur: _RawNode, rel_depth: int) -> None:
        if rel_depth > max_depth or len(labels) >= 2:
            return
        if cur is not root:
            if cur.clickable or cur.editable or cur.checkable:
                return
            if cur.sensitive or _has_sensitive_credential_marker(
                password=cur.password,
                class_name=cur.cls,
                res_id=cur.res_id,
                hint=cur.raw_hint,
                content_desc=cur.raw_content_desc,
                text=cur.raw_text,
                editable=cur.editable,
            ):
                return
            candidate = (cur.raw_text or cur.raw_content_desc or cur.raw_hint).strip()
            if (
                candidate
                and len(candidate) <= 120
                and not _SENSITIVE_MARKER_RE.search(candidate)
            ):
                key = candidate.lower()
                if key not in seen:
                    seen.add(key)
                    labels.append(candidate)
        for ch in cur.children:
            if len(labels) >= 2:
                break
            visit(ch, rel_depth + 1)

    visit(root, 0)
    return labels


def _flatten_and_redact(roots: list[_RawNode], *, redact_emails: bool = False) -> list[UINode]:
    nodes: list[UINode] = []

    def emit(raw: _RawNode, parent_index: int | None, depth: int) -> int:
        idx = len(nodes)
        nid = raw.res_id or f"node_{idx + 1}"

        is_cred = _has_sensitive_credential_marker(
            password=raw.password,
            class_name=raw.cls,
            res_id=raw.res_id,
            hint=raw.raw_hint,
            content_desc=raw.raw_content_desc,
            text=raw.raw_text,
            editable=raw.editable,
        )
        is_sensitive_editable = raw.editable and (
            is_cred or raw.sensitive or _has_sensitive_descendant(raw)
        )
        is_sensitive = bool(raw.sensitive or is_cred or is_sensitive_editable)

        promoted_label = ""
        label_promoted = False
        if not is_sensitive:
            if (
                (raw.clickable or raw.checkable or raw.long_clickable)
                and raw.role != "edit_text"
                and not raw.raw_text.strip()
                and not raw.raw_content_desc.strip()
            ):
                promoted = _collect_promoted_labels(raw, max_depth=4)
                if promoted:
                    promoted_label = promoted[0]
                    label_promoted = True
            elif raw.editable and not raw.password:
                explicit_placeholder = raw.raw_hint.strip() or raw.raw_content_desc.strip()
                if explicit_placeholder and not _SENSITIVE_MARKER_RE.search(explicit_placeholder):
                    promoted_label = explicit_placeholder[:120]
                    label_promoted = True
                else:
                    typed = raw.raw_text.strip()
                    promoted = [
                        lbl
                        for lbl in _collect_promoted_labels(raw, max_depth=3)
                        if not typed or lbl != typed
                    ]
                    if promoted:
                        promoted_label = promoted[0]
                        label_promoted = True

        node_text = raw.raw_text
        node_desc = raw.raw_content_desc
        node_hint = raw.raw_hint

        if raw.password or is_cred or is_sensitive_editable:
            node_text = "[REDACTED]"
            if node_desc:
                node_desc = "[REDACTED]"
            node_hint = "[REDACTED]"
            promoted_label = ""
            label_promoted = False
        elif raw.sensitive or redact_emails:
            # Marked sensitive (e.g. email PII field) without being a credential field
            if _EMAIL_RE.search(node_text) or _EMAIL_RE.search(node_desc) or _EMAIL_RE.search(node_hint):
                node_text = _redact_emails(node_text)
                node_desc = _redact_emails(node_desc)
                node_hint = _redact_emails(node_hint)
                promoted_label = _redact_emails(promoted_label)
            elif raw.sensitive:
                node_text = "[REDACTED]" if node_text else ""
                node_hint = "[REDACTED]" if node_hint else ""
                promoted_label = ""
                label_promoted = False
        elif raw.editable and raw.raw_text.strip():
            # Non-sensitive editable with typed content: redact typed value if email PII present
            node_text = _redact_emails(node_text)

        ui_node = UINode(
            index=idx,
            parent_index=parent_index,
            depth=depth,
            id=nid,
            role=raw.role,
            class_name=raw.cls or raw.role,
            text=node_text,
            content_desc=node_desc,
            hint=node_hint,
            promoted_label=promoted_label,
            label_promoted=label_promoted,
            package_name=raw.pkg,
            bounds=raw.bounds,
            clickable=raw.clickable,
            long_clickable=raw.long_clickable,
            focusable=raw.focusable,
            focused=raw.focused,
            enabled=raw.enabled,
            password=bool(raw.password or is_sensitive_editable or is_cred),
            sensitive=is_sensitive,
            scrollable=raw.scrollable,
            checkable=raw.checkable,
            checked=raw.checked,
            selected=raw.selected,
            editable=raw.editable,
            visible=raw.visible,
        )
        nodes.append(ui_node)
        for ch in raw.children:
            ch_idx = emit(ch, idx, depth + 1)
            ui_node.child_indices.append(ch_idx)
        return idx

    for r in roots:
        emit(r, None, 0)
    return nodes


def _build_drill_regions(nodes: list[UINode], screen_height: int) -> list[DrillRegion]:
    if not nodes:
        return []

    def subtree_stats(root_idx: int) -> tuple[set[int], int, list[str]]:
        desc: set[int] = set()
        act_count = 0
        labels: list[str] = []
        seen_labels: set[str] = set()

        def walk(i: int) -> None:
            nonlocal act_count
            desc.add(i)
            n = nodes[i]
            if n.is_actionable:
                act_count += 1
            if not n.sensitive and not n.password:
                lbl = n.display_label
                if lbl and lbl != "[REDACTED]" and len(labels) < 8:
                    clean = lbl[:48].strip()
                    key = clean.lower()
                    if clean and key not in seen_labels:
                        seen_labels.add(key)
                        labels.append(clean)
            for c in n.child_indices:
                walk(c)

        walk(root_idx)
        return desc, act_count, labels

    candidates: list[int] = []
    for n in nodes:
        l, t, r, b = n.bounds
        if r <= l or b <= t:
            continue
        if (n.depth >= 1 and n.depth <= 6 and len(n.child_indices) >= 2) or (
            n.depth >= 0 and n.scrollable
        ):
            candidates.append(n.index)

    selected: list[int] = []
    covered: set[int] = set()
    for idx in candidates:
        n = nodes[idx]
        if idx in covered and not n.scrollable:
            continue
        desc, act_count, labels = subtree_stats(idx)
        if len(desc) <= 1 and not n.scrollable:
            continue
        if act_count == 0 and not labels and not n.scrollable:
            continue
        selected.append(idx)
        if len(desc) <= 35 or n.scrollable:
            for d in desc:
                if d != idx:
                    covered.add(d)
        if len(selected) >= 12:
            break

    slug_counts: dict[str, int] = {}
    regions: list[DrillRegion] = []
    for idx in selected:
        n = nodes[idx]
        desc, act_count, labels = subtree_stats(idx)
        short_res = _short_resource_name("" if n.id.startswith("node_") else n.id)
        short_cls = _short_class_name(n.class_name)
        _, top, _, bottom = n.bounds
        if short_res and not re.fullmatch(r"(?:content|root|container|main)", short_res, re.I):
            base_slug = _slugify_region(short_res)
        elif re.search(r"Toolbar|AppBar|ActionBar", short_cls, re.I) or (
            top <= 260 and bottom <= 420 and bottom > top
        ):
            base_slug = "header_toolbar"
        elif n.scrollable or re.search(r"RecyclerView|ScrollView|ListView|LazyColumn", short_cls, re.I):
            base_slug = "scrollable_content"
        elif screen_height > 0 and top >= screen_height * 0.78 and bottom > top:
            base_slug = "bottom_bar"
        elif n.promoted_label:
            base_slug = _slugify_region(n.promoted_label)
        else:
            base_slug = _slugify_region(short_cls)

        count = slug_counts.get(base_slug, 0) + 1
        slug_counts[base_slug] = count
        region_name = base_slug if count == 1 else f"{base_slug}_{count}"
        regions.append(
            DrillRegion(
                candidate_id=f"drill.{idx}.{region_name}",
                region=region_name,
                root_node_index=idx,
                class_name=n.class_name,
                bounds=n.bounds,
                scrollable=n.scrollable,
                child_count=max(0, len(desc) - 1),
                actionable_count=act_count,
                sample_labels=tuple(labels),
            )
        )
    return regions


def _compute_snapshot_id(app_package: str, nodes: list[UINode]) -> str:
    h = hashlib.sha256()
    h.update(app_package.encode("utf-8"))
    h.update(b"\0")
    payload = [
        [n.id, n.role, n.text, n.promoted_label, list(n.bounds), n.checked]
        for n in nodes
    ]
    h.update(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    return f"s{h.hexdigest()[:12]}"


def _infer_screen_bounds(nodes: list[UINode], default_w: int = 1080, default_h: int = 2400) -> tuple[int, int]:
    max_r = 0
    max_b = 0
    for n in nodes:
        if n.bounds[2] > max_r:
            max_r = n.bounds[2]
        if n.bounds[3] > max_b:
            max_b = n.bounds[3]
    return (max_r if max_r > 0 else default_w, max_b if max_b > 0 else default_h)


def _collect_static_texts(nodes: list[UINode], limit: int = 60) -> list[str]:
    texts: list[str] = []
    seen: set[str] = set()
    for n in nodes:
        if n.password or n.sensitive:
            continue
        val = (n.text or "").strip()
        if val and val != "[REDACTED]" and len(val) <= 160:
            key = val.lower()
            if key not in seen:
                seen.add(key)
                texts.append(val)
                if len(texts) >= limit:
                    break
    return texts


# ---------------------------------------------------------------------------
# Public Parsers: Android XML, JSON UI Trees, Auto-Detect
# ---------------------------------------------------------------------------


def parse_android_xml(
    xml_string: str,
    *,
    activity_name: str = "",
    redact_emails: bool = False,
    app_functions: list[dict[str, Any]] | None = None,
) -> Observation:
    """Parse Android `uiautomator` / `UiAutomationDaemon` `<hierarchy>` XML."""
    if not isinstance(xml_string, str) or not xml_string.strip():
        raise ObservationError("Empty Android accessibility XML input")
    if len(xml_string.encode("utf-8", errors="ignore")) > MAX_INPUT_BYTES:
        raise ObservationError(f"Accessibility XML exceeds size limit ({MAX_INPUT_BYTES} bytes)")
    try:
        root_el = ET.fromstring(xml_string)
    except ET.ParseError as exc:
        raise ObservationError(f"Malformed accessibility XML: {exc}") from exc
    except RecursionError as exc:
        raise ObservationError(f"Accessibility XML nesting too deep: {exc}") from exc

    tag_name = root_el.tag.split("}")[-1].lower()
    if tag_name != "hierarchy":
        raise ObservationError(f"Expected <hierarchy> root element, got <{root_el.tag}>")

    raw_cost = (root_el.attrib.get("daemonCostMs") or "").strip()
    # Guard against int() on pathological digit strings (Python 3.11+ int digit limit).
    daemon_cost_ms = int(raw_cost) if raw_cost.isdigit() and len(raw_cost) <= 10 else None
    daemon_jar = (root_el.attrib.get("daemonJar") or "").strip() or None

    packages_found: list[str] = []
    node_count = 0

    def build_raw(el: ET.Element, depth: int = 0) -> _RawNode:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_XML_NODES:
            raise ObservationError(f"Accessibility XML node count exceeds limit ({MAX_XML_NODES})")
        if depth > MAX_TREE_DEPTH:
            raise ObservationError(f"Accessibility XML nesting exceeds limit ({MAX_TREE_DEPTH})")
        a = el.attrib
        cls = a.get("class", "")
        res_id = a.get("resource-id", "")
        raw_text = a.get("text", "")
        raw_desc = a.get("content-desc", "")
        raw_hint = a.get("hint", "")
        pkg = a.get("package", "")
        if pkg and pkg not in packages_found:
            packages_found.append(pkg)
        bounds = _parse_bounds(a.get("bounds", ""))
        role = _infer_role(cls)
        clickable = a.get("clickable") == "true"
        long_clickable = a.get("long-clickable") == "true"
        focusable = a.get("focusable") == "true"
        focused = a.get("focused") == "true"
        enabled = a.get("enabled", "true") != "false"
        password = a.get("password") == "true"
        sensitive = a.get("sensitive") == "true"
        scrollable = a.get("scrollable") == "true"
        checkable = a.get("checkable") == "true"
        checked = a.get("checked") == "true"
        selected = a.get("selected") == "true"
        editable = role == "edit_text" or a.get("editable") == "true"
        visible = a.get("visible-to-user", "true") != "false"

        children: list[_RawNode] = []
        for child_el in el:
            if child_el.tag.split("}")[-1].lower() == "node":
                children.append(build_raw(child_el, depth + 1))

        return _RawNode(
            res_id=res_id,
            cls=cls,
            role=role,
            raw_text=raw_text,
            raw_content_desc=raw_desc,
            raw_hint=raw_hint,
            pkg=pkg,
            bounds=bounds,
            clickable=clickable,
            long_clickable=long_clickable,
            focusable=focusable,
            focused=focused,
            enabled=enabled,
            password=password,
            sensitive=sensitive,
            scrollable=scrollable,
            checkable=checkable,
            checked=checked,
            selected=selected,
            editable=editable,
            visible=visible,
            children=children,
        )

    raw_roots: list[_RawNode] = []
    for child in root_el:
        if child.tag.split("}")[-1].lower() == "node":
            raw_roots.append(build_raw(child))

    if not raw_roots:
        raise ObservationError("Zero <node> elements parsed from <hierarchy> XML")

    counters = {"pruned": 0, "collapsed": 0}
    try:
        visible_roots: list[_RawNode] = []
        for r in raw_roots:
            visible_roots.extend(_prune_invisible(r, counters))

        if not visible_roots:
            raise ObservationError("Zero visible nodes with valid bounds in <hierarchy> XML")

        collapsed_roots = [_collapse_compose_wrappers(r, counters) for r in visible_roots]
        nodes = _flatten_and_redact(collapsed_roots, redact_emails=redact_emails)
    except RecursionError as exc:
        raise ObservationError(f"Accessibility XML tree too deep to process: {exc}") from exc

    non_system = next((p for p in packages_found if p not in _SYSTEM_PACKAGES), None)
    foreground_pkg = non_system or (packages_found[0] if packages_found else "unknown.package")

    refs = _assign_refs(nodes)
    screen_w, screen_h = _infer_screen_bounds(nodes)
    drill_regions = _build_drill_regions(nodes, screen_h)
    static_texts = _collect_static_texts(nodes)
    snapshot_id = _compute_snapshot_id(foreground_pkg, nodes)

    return Observation(
        app_package=foreground_pkg,
        activity_name=activity_name,
        snapshot_id=snapshot_id,
        nodes=nodes,
        refs=refs,
        drill_regions=drill_regions,
        static_texts=static_texts,
        screen_width=screen_w,
        screen_height=screen_h,
        daemon_cost_ms=daemon_cost_ms,
        daemon_jar=daemon_jar,
        collapsed_wrapper_count=counters["collapsed"],
        pruned_node_count=counters["pruned"],
        source_format="xml",
        app_functions=list(app_functions or []),
    )


def parse_json_ui_tree(
    data: str | dict[str, Any] | list[dict[str, Any]],
    *,
    redact_emails: bool = False,
    app_functions: list[dict[str, Any]] | None = None,
) -> Observation:
    """Parse JSON UI-tree fixtures (`playground_stations_fixture.json`, `sample_app_fixture.json`,
    `phone-lab.tree.v1`, or Wave-2 raw node lists)."""
    if isinstance(data, str):
        if len(data.encode("utf-8", errors="ignore")) > MAX_INPUT_BYTES:
            raise ObservationError(f"JSON UI tree exceeds size limit ({MAX_INPUT_BYTES} bytes)")
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ObservationError(f"Malformed JSON UI tree: {exc}") from exc
        except RecursionError as exc:
            raise ObservationError(f"JSON UI tree nested too deeply: {exc}") from exc
    else:
        parsed = data

    if isinstance(parsed, list):
        raw_list = parsed
        app_pkg = "unknown.package"
        activity_name = ""
        screen_w, screen_h = 1080, 2400
    elif isinstance(parsed, dict):
        raw_list = parsed.get("nodes")
        if not isinstance(raw_list, list):
            raise ObservationError("JSON UI tree object must contain a 'nodes' list")
        app_pkg = str(
            parsed.get("appPackage")
            or parsed.get("app_package")
            or parsed.get("package")
            or "unknown.package"
        )
        activity_name = str(parsed.get("activityName") or parsed.get("activity_name") or "")
        screen_w = _coerce_int(parsed.get("screen_width") or parsed.get("width") or 0, "screen_width")
        screen_h = _coerce_int(parsed.get("screen_height") or parsed.get("height") or 0, "screen_height")
    else:
        raise ObservationError("JSON UI tree must be an object or list of nodes")

    if not raw_list:
        raise ObservationError("JSON UI tree contains zero nodes")
    if len(raw_list) > MAX_XML_NODES:
        raise ObservationError(f"JSON UI tree node count exceeds limit ({MAX_XML_NODES})")

    # Build _RawNode list and optional parent-child hierarchy if parent/i indices exist
    raw_nodes: list[_RawNode] = []
    index_map: dict[int, _RawNode] = {}
    parent_refs: list[int | None] = []

    for pos, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise ObservationError(f"Node at index {pos} must be a JSON object")
        bounds_raw = item.get("bounds")
        if isinstance(bounds_raw, str):
            bounds = _parse_bounds(bounds_raw)
        elif isinstance(bounds_raw, (list, tuple)) and len(bounds_raw) == 4:
            bounds = tuple(_coerce_int(v, "bounds") for v in bounds_raw)  # type: ignore[assignment]
        else:
            bounds = (0, 0, 0, 0)

        cls = str(item.get("class") or item.get("className") or item.get("class_name") or "")
        explicit_role = str(item.get("role") or "")
        role = _infer_role(cls, explicit_role)
        res_id = str(item.get("resource_id") or item.get("resource-id") or item.get("id") or "")
        raw_text = str(item.get("text") or "")
        raw_desc = str(item.get("content_desc") or item.get("content-desc") or item.get("desc") or "")
        raw_hint = str(item.get("hint") or "")
        pkg = str(item.get("package") or item.get("packageName") or app_pkg)
        editable = bool(item.get("editable")) or role == "edit_text"
        scrollable = bool(item.get("scrollable")) or role == "scroll_view"
        visible = item.get("visible", True) is not False

        rn = _RawNode(
            res_id=res_id,
            cls=cls or role,
            role=role,
            raw_text=raw_text,
            raw_content_desc=raw_desc,
            raw_hint=raw_hint,
            pkg=pkg,
            bounds=bounds,
            clickable=bool(item.get("clickable", False)),
            long_clickable=bool(item.get("long_clickable", item.get("longClickable", False))),
            focusable=bool(item.get("focusable", False)),
            focused=bool(item.get("focused", False)),
            enabled=item.get("enabled", True) is not False,
            password=bool(item.get("password", False)),
            sensitive=bool(item.get("sensitive", False)),
            scrollable=scrollable,
            checkable=bool(item.get("checkable", False)),
            checked=bool(item.get("checked", False)),
            selected=bool(item.get("selected", False)),
            editable=editable,
            visible=visible,
        )
        raw_nodes.append(rn)
        node_key = item.get("i", pos)
        if isinstance(node_key, int) and not isinstance(node_key, bool):
            index_map[node_key] = rn
        p_idx = item.get("parent", item.get("parentIndex"))
        parent_refs.append(p_idx if isinstance(p_idx, int) and not isinstance(p_idx, bool) else None)

    # Fail closed on parent cycles and over-deep chains (iterative, no recursion).
    parent_by_id: dict[int, _RawNode | None] = {}
    for rn, p_idx in zip(raw_nodes, parent_refs):
        parent_by_id[id(rn)] = index_map.get(p_idx) if p_idx is not None else None
    for rn, p_idx in zip(raw_nodes, parent_refs):
        seen: set[int] = {id(rn)}
        depth = 0
        cur = parent_by_id.get(id(rn))
        while cur is not None:
            if id(cur) in seen:
                raise ObservationError("JSON UI tree contains a parent cycle")
            seen.add(id(cur))
            depth += 1
            if depth > MAX_TREE_DEPTH:
                raise ObservationError(f"JSON UI tree nesting exceeds limit ({MAX_TREE_DEPTH})")
            cur = parent_by_id.get(id(cur))

    roots: list[_RawNode] = []
    for rn, p_idx in zip(raw_nodes, parent_refs):
        if p_idx is not None and p_idx in index_map and index_map[p_idx] is not rn:
            index_map[p_idx].children.append(rn)
        else:
            roots.append(rn)

    counters = {"pruned": 0, "collapsed": 0}
    visible_roots: list[_RawNode] = []
    for r in roots:
        visible_roots.extend(_prune_invisible(r, counters))

    if not visible_roots:
        raise ObservationError("JSON UI tree contains zero visible nodes with valid bounds")

    collapsed_roots = [_collapse_compose_wrappers(r, counters) for r in visible_roots]
    nodes = _flatten_and_redact(collapsed_roots, redact_emails=redact_emails)

    if app_pkg == "unknown.package":
        pkg_cand = next((n.package_name for n in nodes if n.package_name and n.package_name not in _SYSTEM_PACKAGES), None)
        if pkg_cand:
            app_pkg = pkg_cand

    refs = _assign_refs(nodes)
    inferred_w, inferred_h = _infer_screen_bounds(nodes)
    final_w = screen_w if screen_w > 0 else inferred_w
    final_h = screen_h if screen_h > 0 else inferred_h
    drill_regions = _build_drill_regions(nodes, final_h)
    static_texts = _collect_static_texts(nodes)
    snapshot_id = _compute_snapshot_id(app_pkg, nodes)

    return Observation(
        app_package=app_pkg,
        activity_name=activity_name,
        snapshot_id=snapshot_id,
        nodes=nodes,
        refs=refs,
        drill_regions=drill_regions,
        static_texts=static_texts,
        screen_width=final_w,
        screen_height=final_h,
        collapsed_wrapper_count=counters["collapsed"],
        pruned_node_count=counters["pruned"],
        source_format="json",
        app_functions=list(app_functions or []),
    )


def parse_observation(
    source: str | dict[str, Any] | list[dict[str, Any]],
    *,
    redact_emails: bool = False,
    app_functions: list[dict[str, Any]] | None = None,
) -> Observation:
    """Auto-detect and parse either Android XML or JSON UI-tree fixtures."""
    if isinstance(source, (dict, list)):
        return parse_json_ui_tree(source, redact_emails=redact_emails, app_functions=app_functions)
    if not isinstance(source, str) or not source.strip():
        raise ObservationError("Empty observation source")
    stripped = source.lstrip()
    if stripped.startswith("<"):
        return parse_android_xml(source, redact_emails=redact_emails, app_functions=app_functions)
    return parse_json_ui_tree(source, redact_emails=redact_emails, app_functions=app_functions)


# ---------------------------------------------------------------------------
# Compact <=600-token Serializer
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Deterministic token estimator: ceil(len(text) / 4)."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def _format_node_line(node: UINode) -> str:
    ref_part = f"[{node.ref}]" if node.ref else f"[#{node.index}]"
    flags: list[str] = []
    if node.clickable:
        flags.append("click")
    if node.long_clickable:
        flags.append("long")
    if node.editable:
        flags.append("edit")
    if node.scrollable:
        flags.append("scroll")
    if node.checkable:
        flags.append("checked" if node.checked else "check")
    if node.focused:
        flags.append("focus")
    if node.password or node.sensitive:
        flags.append("sensitive")

    label = node.display_label
    if len(label) > 48:
        label = label[:45] + "..."
    label_part = f' "{label}"' if label else ""

    short_id = _short_resource_name(node.id)
    id_part = ""
    if short_id and not short_id.startswith("node_") and short_id != label:
        id_part = f" id={short_id[:28]}"

    flag_part = f" ({','.join(flags)})" if flags else ""
    cx, cy = node.center
    return f"{ref_part} {node.role}{label_part}{id_part}{flag_part} @({cx},{cy})"


def serialize_observation(
    observation: Observation,
    *,
    max_tokens: int = MAX_OBSERVATION_TOKENS,
    app_functions: list[dict[str, Any]] | None = None,
) -> str:
    """Serialize an Observation into a compact prompt representation enforcing <=600 tokens.

    Priority pruning order:
    1. Header + AppFunctions manifest summary (if provided) + DrillRegions summary (if present).
    2. Interactive/actionable/editable/scrollable nodes (preserving screen order within tier).
    3. Non-interactive informative text nodes (deduplicated boilerplate collapsed).
    """
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    budget = min(max_tokens, MAX_OBSERVATION_TOKENS)
    max_chars = budget * 4

    effective_fns = app_functions if app_functions is not None else observation.app_functions

    act_suffix = f" ACT={observation.activity_name}" if observation.activity_name else ""
    header = (
        f"APP={observation.app_package}{act_suffix} "
        f"SCREEN={observation.screen_width}x{observation.screen_height} "
        f"SNAP={observation.snapshot_id}"
    )

    lines: list[str] = [header]

    # Attach AppFunctions manifest summary if provided
    if effective_fns:
        fn_tokens: list[str] = []
        for fn in effective_fns:
            name = str(fn.get("function_name") or fn.get("functionName") or fn.get("name") or "").strip()
            if name:
                pkg = str(fn.get("app_package") or fn.get("appPackage") or "").strip()
                fn_tokens.append(f"{pkg}:{name}" if pkg and pkg != observation.app_package else name)
        if fn_tokens:
            af_line = "APP_FUNCTIONS: " + ", ".join(fn_tokens[:8])
            if len(af_line) > 180:
                af_line = af_line[:177] + "..."
            lines.append(af_line)

    # Attach DrillRegions summary if present
    if observation.drill_regions:
        dr_parts = [
            f"{dr.region}(act={dr.actionable_count}{',scroll' if dr.scrollable else ''})"
            for dr in observation.drill_regions[:6]
        ]
        dr_line = "DRILL: " + ", ".join(dr_parts)
        if len(dr_line) > 180:
            dr_line = dr_line[:177] + "..."
        lines.append(dr_line)

    # Partition nodes by priority: actionable first, then unique non-interactive labels
    actionable_nodes: list[UINode] = []
    informative_nodes: list[UINode] = []
    seen_static: set[str] = set()

    for node in observation.nodes:
        if not node.visible:
            continue
        if node.is_actionable:
            actionable_nodes.append(node)
        else:
            lbl = node.display_label
            if lbl and lbl != "[REDACTED]":
                norm = lbl.lower()
                if norm not in seen_static:
                    seen_static.add(norm)
                    informative_nodes.append(node)

    # Reserve exact character budget for fixed metadata lines
    # Truncate fixed lines if caller asked for a tiny budget
    prefix_text = "\n".join(lines)
    if len(prefix_text) > max_chars:
        prefix_text = prefix_text[:max_chars]
        return prefix_text

    out_lines = list(lines)
    current_len = len(prefix_text)

    ordered_candidates = actionable_nodes + informative_nodes
    omitted = 0
    for idx, node in enumerate(ordered_candidates):
        line = _format_node_line(node)
        added_len = 1 + len(line)  # newline + line
        # Keep room for an optional truncation footer if more nodes follow
        remaining = len(ordered_candidates) - idx - 1
        reserve = 24 if remaining > 0 else 0
        if current_len + added_len + reserve <= max_chars:
            out_lines.append(line)
            current_len += added_len
        else:
            omitted = len(ordered_candidates) - idx
            break

    if omitted > 0:
        footer = f"... (+{omitted} pruned)"
        if current_len + 1 + len(footer) <= max_chars:
            out_lines.append(footer)

    rendered = "\n".join(out_lines)
    if estimate_tokens(rendered) > budget:
        rendered = rendered[:max_chars]
    return rendered
