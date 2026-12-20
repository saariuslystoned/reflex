"""Deterministic AccessibilityService candidate compiler (Reflex Gate A).

Compiles a parsed `Observation`, Android XML string, or raw JSON UI-node list
(Wave-2 schema: `node_id`/`class`/`contentDescription`/`resourceId`/`parent_id`)
into a canonical `CompiledScreen`:

- merges nested clickable duplicate wrappers (prevents probability splitting),
- keeps top `K <= 48` actionable candidates + virtual global actions,
- enforces token budget `L <= 384` (configurable to 512) with `[CAND_i]` anchors,
- computes deterministic `screen_generation` + per-candidate `node_hash`
  (Time-of-Check pre-tap verification).

Stdlib only. Token estimator matches `reflex.contract.observer.estimate_tokens`
(`ceil(chars/4)`).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from reflex.contract.observer import Observation, UINode, estimate_tokens, parse_observation

GLOBAL_ACTIONS: tuple[str, ...] = (
    "[BACK]", "[HOME]", "[SCROLL_DOWN]", "[SCROLL_UP]", "[WAIT]", "[DONE]", "[ABSTAIN]",
)
DEFAULT_K = 48
DEFAULT_L = 384
MAX_L = 512

_WS_RE = re.compile(r"\s+")


def _norm_label(s: str) -> str:
    return _WS_RE.sub(" ", (s or "").strip()).lower()


def _norm_bounds(b: Any) -> tuple[int, int, int, int]:
    try:
        l, t, r, bb = (int(v) for v in list(b)[:4])  # type: ignore[arg-type]
    except Exception:
        return (0, 0, 0, 0)
    return (min(l, r), min(t, bb), max(l, r), max(t, bb))


def _area(b: tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    il, it, ir, ib = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ir - il) * max(0, ib - it)
    union = _area(a) + _area(b) - inter
    return (inter / union) if union > 0 else 0.0


def _containment(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    il, it, ir, ib = max(inner[0], outer[0]), max(inner[1], outer[1]), min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, ir - il) * max(0, ib - it)
    a = _area(inner)
    return (inter / a) if a > 0 else 0.0


def _short_id(res: str) -> str:
    if not res:
        return ""
    if ":id/" in res:
        return res.split(":id/", 1)[1]
    return res.rsplit("/", 1)[-1] if "/" in res else res


@dataclass
class _Flat:
    node_id: str
    parent_id: str | None
    class_name: str
    role: str
    text: str
    content_desc: str
    hint: str
    resource_id: str
    bounds: tuple[int, int, int, int]
    clickable: bool
    long_clickable: bool
    editable: bool
    scrollable: bool
    checkable: bool
    enabled: bool
    occluded: bool
    offscreen: bool
    children: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        for v in (self.text, self.content_desc, self.hint):
            if v and v.strip():
                return v.strip()
        s = _short_id(self.resource_id)
        return s if s and not s.startswith("node_") else ""

    @property
    def actionable(self) -> bool:
        # Offscreen-but-present nodes stay candidates (executor scrolls first);
        # occluded/disabled nodes are not tappable and drop out.
        if not self.enabled or self.occluded:
            return False
        if self.clickable or self.long_clickable or self.editable or self.scrollable or self.checkable:
            return True
        # labeled interactive: enabled + label + interactive-ish class (Wave-2
        # multi/lag nodes often omit `clickable`).
        cls = (self.class_name or self.role or "").lower()
        if self.label and any(k in cls for k in ("button", "edittext", "imageview", "view", "textview", "switch", "checkbox", "recycler")):
            return True
        return bool(self.label and not cls)


def _flat_from_observation(obs: Observation) -> tuple[str, list[_Flat]]:
    by_idx = {n.index: n for n in obs.nodes}
    flats: list[_Flat] = []
    for n in obs.nodes:
        parent = by_idx.get(n.parent_index) if n.parent_index is not None else None
        flats.append(_Flat(
            node_id=n.ref or n.id or f"n{n.index}",
            parent_id=(parent.ref or parent.id) if parent else None,
            class_name=n.class_name, role=n.role,
            text=n.text if n.text != "[REDACTED]" else "",
            content_desc=n.content_desc if n.content_desc != "[REDACTED]" else "",
            hint=n.hint if n.hint != "[REDACTED]" else "",
            resource_id=n.id, bounds=_norm_bounds(n.bounds),
            clickable=n.clickable, long_clickable=n.long_clickable,
            editable=n.editable, scrollable=n.scrollable, checkable=n.checkable,
            enabled=n.enabled, occluded=False, offscreen=False,
        ))
    return obs.app_package or "unknown.package", flats


def _flat_from_dicts(nodes: list[dict[str, Any]], package_name: str) -> list[_Flat]:
    flats: list[_Flat] = []
    for i, item in enumerate(nodes):
        if not isinstance(item, dict):
            continue
        cls = str(item.get("class") or item.get("class_name") or item.get("className") or item.get("role") or "")
        role = str(item.get("role") or cls or "view")
        edit = bool(item.get("editable")) or "edittext" in cls.lower() or role == "edit_text"
        scroll = bool(item.get("scrollable")) or "recycler" in cls.lower() or "scrollview" in cls.lower()
        pid = item.get("parent_id", item.get("parentId"))
        flats.append(_Flat(
            node_id=str(item.get("node_id") or item.get("nodeId") or item.get("id") or f"n{i + 1}"),
            parent_id=str(pid) if pid else None,
            class_name=cls, role=role,
            text=str(item.get("text") or ""),
            content_desc=str(item.get("contentDescription") or item.get("content_desc") or item.get("desc") or ""),
            hint=str(item.get("hint") or ""),
            resource_id=str(item.get("resourceId") or item.get("resource_id") or item.get("id") or ""),
            bounds=_norm_bounds(item.get("bounds") or (0, 0, 0, 0)),
            clickable=bool(item.get("clickable", False)),
            long_clickable=bool(item.get("long_clickable", item.get("longClickable", False))),
            editable=edit, scrollable=scroll, checkable=bool(item.get("checkable", False)),
            enabled=item.get("enabled", True) is not False,
            occluded=bool(item.get("occluded", False)), offscreen=bool(item.get("offscreen", False)),
        ))
    # de-dup node_ids (Wave-2 lag trees repeat n02): suffix later dups, keep first
    seen: dict[str, int] = {}
    for f in flats:
        c = seen.get(f.node_id, 0) + 1
        seen[f.node_id] = c
        if c > 1:
            f.node_id = f"{f.node_id}#dup{c}"
    return flats


@dataclass(frozen=True)
class Candidate:
    index: int
    anchor: str
    node_ids: tuple[str, ...]
    label: str
    text: str
    content_desc: str
    resource_id: str
    hint: str
    class_name: str
    role: str
    bounds: tuple[int, int, int, int]
    center: tuple[int, int]
    clickable: bool
    long_clickable: bool
    editable: bool
    scrollable: bool
    checkable: bool
    enabled: bool
    node_hash: str
    is_global: bool = False
    global_kind: str | None = None

    def line(self) -> str:
        flags = [k for k, v in (("click", self.clickable), ("long", self.long_clickable),
                                 ("edit", self.editable), ("scroll", self.scrollable),
                                 ("check", self.checkable)) if v]
        lbl = self.label[:48].replace('"', "'")
        sid = _short_id(self.resource_id)
        parts = [self.anchor, (self.class_name.rsplit(".", 1)[-1] or self.role or "View")]
        if lbl:
            parts.append(f'"{lbl}"')
        if sid and sid.lower() != lbl.lower() and not sid.startswith("node_"):
            parts.append(f"id={sid[:28]}")
        if flags:
            parts.append(f"({','.join(flags)})")
        parts.append(f"@({self.center[0]},{self.center[1]})")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "anchor": self.anchor, "node_ids": list(self.node_ids),
                "label": self.label, "class_name": self.class_name, "bounds": list(self.bounds),
                "center": list(self.center), "node_hash": self.node_hash,
                "is_global": self.is_global, "global_kind": self.global_kind}


@dataclass
class CompiledScreen:
    package_name: str
    screen_generation: str
    candidates: list[Candidate]
    globals: tuple[str, ...]
    serialized: str
    token_count: int
    requested_k: int
    requested_l: int
    raw_node_count: int
    actionable_count: int
    merged_count: int
    dropped_by_k: tuple[str, ...]
    dropped_by_l: tuple[str, ...]
    invalid_bounds_count: int = 0

    def kept_node_ids(self) -> set[str]:
        out: set[str] = set()
        for c in self.candidates:
            if not c.is_global:
                out.update(c.node_ids)
                out.update(n.split("#dup")[0] for n in c.node_ids)
        return out

    def candidate_for_node(self, node_id: str) -> Candidate | None:
        for c in self.candidates:
            if c.is_global:
                continue
            if node_id in c.node_ids or node_id in {n.split("#dup")[0] for n in c.node_ids}:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        return {"package_name": self.package_name, "screen_generation": self.screen_generation,
                "candidates": [c.to_dict() for c in self.candidates], "globals": list(self.globals),
                "token_count": self.token_count, "requested_k": self.requested_k,
                "requested_l": self.requested_l, "raw_node_count": self.raw_node_count,
                "actionable_count": self.actionable_count, "merged_count": self.merged_count,
                "dropped_by_k": list(self.dropped_by_k), "dropped_by_l": list(self.dropped_by_l)}


def _node_hash(pkg: str, f: _Flat, bounds: tuple[int, int, int, int], label: str) -> str:
    raw = f"{pkg}|{f.resource_id}|{_norm_label(label)}|{bounds}|{f.class_name}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compile_screen(
    source: Observation | str | list[dict[str, Any]] | dict[str, Any],
    *,
    package_name: str | None = None,
    max_candidates: int = DEFAULT_K,
    max_tokens: int = DEFAULT_L,
) -> CompiledScreen:
    """Compile `source` into a canonical `CompiledScreen` (deterministic)."""
    if not (1 <= max_candidates <= 48):
        raise ValueError("max_candidates (K) must be in 1..48")
    if not (16 <= max_tokens <= MAX_L):
        raise ValueError(f"max_tokens (L) must be in 16..{MAX_L}")

    if isinstance(source, Observation):
        pkg, flats = _flat_from_observation(source)
    elif isinstance(source, str):
        obs = parse_observation(source)
        pkg, flats = _flat_from_observation(obs)
    elif isinstance(source, dict) and isinstance(source.get("nodes"), list):
        pkg = str(source.get("appPackage") or source.get("app_package") or source.get("package") or "unknown.package")
        flats = _flat_from_dicts(list(source["nodes"]), pkg)
    elif isinstance(source, list):
        pkg = "unknown.package"
        flats = _flat_from_dicts(source, pkg)
    else:
        raise ValueError("Unsupported compile source (Observation | XML/JSON str | node list | {nodes})")
    if package_name:
        pkg = package_name

    raw_count = len(flats)
    invalid = sum(1 for f in flats if _area(f.bounds) <= 0)
    by_id = {f.node_id: f for f in flats}
    for f in flats:
        if f.parent_id and f.parent_id in by_id and f.parent_id != f.node_id:
            by_id[f.parent_id].children.append(f.node_id)

    # --- merge nested clickable duplicate wrappers -------------------------
    merged_away: set[str] = set()
    merge_into: dict[str, list[str]] = {}  # survivor -> absorbed ids
    merged_count = 0
    # deepest-first so chains collapse deterministically
    def depth(f: _Flat, seen: frozenset[str] = frozenset()) -> int:
        if not f.parent_id or f.parent_id not in by_id or f.node_id in seen:
            return 0
        return 1 + depth(by_id[f.parent_id], seen | {f.node_id})

    for f in sorted(flats, key=lambda x: (-depth(x), x.bounds[1], x.bounds[0], x.node_id)):
        if f.node_id in merged_away or not f.parent_id or f.parent_id in merged_away:
            continue
        p = by_id.get(f.parent_id)
        if p is None:
            continue
        live_children = [c for c in p.children if c not in merged_away]
        if len(live_children) != 1:
            continue
        if not p.enabled or not (p.clickable or p.long_clickable or p.actionable):
            continue
        same_label = _norm_label(f.label) and _norm_label(f.label) == _norm_label(p.label)
        overlap = _iou(f.bounds, p.bounds) >= 0.5 or _containment(f.bounds, p.bounds) >= 0.8 or _containment(p.bounds, f.bounds) >= 0.8
        child_relevant = f.clickable or f.long_clickable or f.editable or bool(f.label)
        if child_relevant and (same_label or overlap):
            # Survivor = the clickable node (its bounds are the tap target);
            # label = inner label. Never absorb into a non-candidate parent.
            if p.clickable or p.long_clickable or not (f.clickable or f.long_clickable):
                surv, dead = p, f
            else:
                surv, dead = f, p
            merged_away.add(dead.node_id)
            merge_into.setdefault(surv.node_id, []).append(dead.node_id)
            merge_into[surv.node_id].extend(merge_into.pop(dead.node_id, []))
            if f.label and not surv.label:
                surv.text, surv.content_desc = f.text, f.content_desc
            surv.clickable = surv.clickable or dead.clickable
            surv.long_clickable = surv.long_clickable or dead.long_clickable
            surv.editable = surv.editable or dead.editable
            if surv is f:
                f.parent_id = p.parent_id  # reparent survivor up the chain
            merged_count += 1

    survivors = [f for f in flats if f.node_id not in merged_away]
    actionable = [f for f in survivors if f.actionable and _area(f.bounds) > 0]

    def sort_key(f: _Flat):
        tier = 0 if (f.clickable or f.editable) else (1 if (f.long_clickable or f.scrollable or f.checkable) else 2)
        return (tier, 0 if f.label else 1, f.bounds[1], f.bounds[0], f.node_id)

    actionable.sort(key=sort_key)
    kept = actionable[:max_candidates]
    dropped_k = tuple(f.node_id for f in actionable[max_candidates:])

    def build_candidates(flist: list[_Flat]) -> list[Candidate]:
        out: list[Candidate] = []
        for i, f in enumerate(flist):
            ids = tuple([f.node_id] + merge_into.get(f.node_id, []))
            cx, cy = (f.bounds[0] + f.bounds[2]) // 2, (f.bounds[1] + f.bounds[3]) // 2
            out.append(Candidate(
                index=i, anchor=f"[CAND_{i}]", node_ids=ids, label=f.label, text=f.text,
                content_desc=f.content_desc, resource_id=f.resource_id, hint=f.hint,
                class_name=f.class_name, role=f.role, bounds=f.bounds, center=(cx, cy),
                clickable=f.clickable, long_clickable=f.long_clickable, editable=f.editable,
                scrollable=f.scrollable, checkable=f.checkable, enabled=f.enabled,
                node_hash=_node_hash(pkg, f, f.bounds, f.label)))
        for j, g in enumerate(GLOBAL_ACTIONS):
            out.append(Candidate(
                index=len(flist) + j, anchor=g, node_ids=(), label=g, text="", content_desc="",
                resource_id="", hint="", class_name="Global", role="global", bounds=(0, 0, 0, 0),
                center=(0, 0), clickable=False, long_clickable=False, editable=False,
                scrollable=g in ("[SCROLL_DOWN]", "[SCROLL_UP]"), checkable=False, enabled=True,
                node_hash=hashlib.sha256(f"{pkg}|global|{g}".encode()).hexdigest()[:16],
                is_global=True, global_kind=g))
        return out

    def render(cands: list[Candidate], gen: str) -> str:
        lines = [f"APP={pkg} GEN={gen} K={sum(1 for c in cands if not c.is_global)}"]
        lines += [c.line() for c in cands if not c.is_global]
        lines.append("GLOBAL: " + " ".join(GLOBAL_ACTIONS))
        return "\n".join(lines)

    def generation_of(flist: list[_Flat]) -> str:
        canon = "\n".join(f"{_norm_label(f.label)}|{f.class_name}|{f.bounds}|{int(f.clickable)},{int(f.editable)},{int(f.scrollable)}" for f in flist)
        return "g" + hashlib.sha256(f"{pkg}\n{canon}".encode("utf-8")).hexdigest()[:16]

    dropped_l: list[str] = []
    cur = list(kept)
    while True:
        cands = build_candidates(cur)
        gen = generation_of(cur)
        text = render(cands, gen)
        if estimate_tokens(text) <= max_tokens or not cur:
            break
        dropped_l.append(cur.pop().node_id)  # drop lowest priority (tail)

    cands = build_candidates(cur)
    gen = generation_of(cur)
    text = render(cands, gen)
    return CompiledScreen(
        package_name=pkg, screen_generation=gen, candidates=cands, globals=GLOBAL_ACTIONS,
        serialized=text, token_count=estimate_tokens(text), requested_k=max_candidates,
        requested_l=max_tokens, raw_node_count=raw_count, actionable_count=len(actionable),
        merged_count=merged_count, dropped_by_k=dropped_k,
        dropped_by_l=tuple(reversed(dropped_l)), invalid_bounds_count=invalid)


__all__ = ["Candidate", "CompiledScreen", "GLOBAL_ACTIONS", "DEFAULT_K", "DEFAULT_L", "MAX_L", "compile_screen"]
