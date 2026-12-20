"""Strict JSON Action Schema, parser, and Observation/bounds validator."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from reflex.contract.observer import Observation, UINode, tap_point

ACTION_KINDS: tuple[str, ...] = (
    "tap",
    "long_press",
    "type",
    "swipe",
    "back",
    "home",
    "open_app",
    "wait",
    "done",
    "abstain",
    "app_function",
)

_PACKAGE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+$")
_FUNCTION_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.#]{0,239}$")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_SWIPE_DIRECTIONS = frozenset({"up", "down", "left", "right"})

# Untrusted model output bounds: cap parse work and container depth.
MAX_ACTION_PAYLOAD_BYTES = 256_000
MAX_PARAMS_DEPTH = 32

_ALLOWED_KEYS_BY_KIND: dict[str, frozenset[str]] = {
    "tap": frozenset({"kind", "action", "ref", "node_id", "label", "x", "y", "thought"}),
    "long_press": frozenset({"kind", "action", "ref", "node_id", "label", "x", "y", "duration_ms", "thought"}),
    "type": frozenset({"kind", "action", "ref", "node_id", "label", "x", "y", "text", "clear_first", "thought"}),
    "swipe": frozenset(
        {
            "kind",
            "action",
            "ref",
            "from",
            "to",
            "start",
            "end",
            "start_x",
            "start_y",
            "end_x",
            "end_y",
            "direction",
            "duration_ms",
            "thought",
        }
    ),
    "back": frozenset({"kind", "action", "thought"}),
    "home": frozenset({"kind", "action", "thought"}),
    "open_app": frozenset({"kind", "action", "package", "activity", "thought"}),
    "wait": frozenset({"kind", "action", "ms", "duration_ms", "thought"}),
    "done": frozenset({"kind", "action", "reason", "summary", "thought"}),
    "abstain": frozenset({"kind", "action", "reason", "category", "thought"}),
    "app_function": frozenset({"kind", "action", "function_name", "app_package", "params", "thought"}),
}


class ActionValidationError(ValueError):
    """Raised when an action JSON payload fails strict schema or observation validation."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _load_json_object(text: str, context: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ActionValidationError(f"Malformed action JSON ({context}): {exc}") from exc
    except RecursionError as exc:
        raise ActionValidationError(f"Action JSON nested too deeply ({context})") from exc
    if not isinstance(parsed, dict):
        raise ActionValidationError(f"Action JSON root must be an object ({context})")
    return parsed


def _check_depth(value: Any, max_depth: int) -> bool:
    stack = [(value, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return False
        if isinstance(cur, dict):
            stack.extend((v, depth + 1) for v in cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend((v, depth + 1) for v in cur)
    return True


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ActionValidationError("Empty action payload")
    if len(raw_text.encode("utf-8", errors="ignore")) > MAX_ACTION_PAYLOAD_BYTES:
        raise ActionValidationError(f"Action payload exceeds size limit ({MAX_ACTION_PAYLOAD_BYTES} bytes)")
    stripped = raw_text.strip()

    # 1. Try direct JSON object parse
    try:
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ActionValidationError("Action JSON root must be an object")
        return parsed
    except json.JSONDecodeError:
        pass
    except RecursionError as exc:
        raise ActionValidationError(f"Action JSON nested too deeply: {exc}") from exc

    # 2. Try fenced markdown ```json ... ``` block (must contain exactly one object)
    fenced_matches = _FENCED_JSON_RE.findall(stripped)
    if len(fenced_matches) == 1:
        parsed = _load_json_object(fenced_matches[0], "fenced block")
        return parsed
    if len(fenced_matches) > 1:
        raise ActionValidationError("Multiple JSON blocks found; fail-closed on ambiguity")

    # 3. Try scanning a single balanced JSON object with non-conflicting surrounding text
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidate = stripped[start : end + 1]
        return _load_json_object(candidate, "embedded object")

    raise ActionValidationError("No valid JSON action object found")


@dataclass(frozen=True)
class Action:
    kind: str
    ref: str | None = None
    node_id: str | None = None
    label: str | None = None
    x: int | None = None
    y: int | None = None
    text: str | None = None
    clear_first: bool = True
    start: tuple[int, int] | None = None
    end: tuple[int, int] | None = None
    direction: str | None = None
    duration_ms: int | None = None
    package: str | None = None
    activity: str | None = None
    reason: str | None = None
    category: str | None = None
    function_name: str | None = None
    app_package: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    thought: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.ref is not None:
            out["ref"] = self.ref
        if self.node_id is not None:
            out["node_id"] = self.node_id
        if self.label is not None:
            out["label"] = self.label
        if self.x is not None:
            out["x"] = self.x
        if self.y is not None:
            out["y"] = self.y
        if self.text is not None:
            out["text"] = self.text
        if self.kind == "type":
            out["clear_first"] = self.clear_first
        if self.start is not None:
            out["from"] = list(self.start)
        if self.end is not None:
            out["to"] = list(self.end)
        if self.direction is not None:
            out["direction"] = self.direction
        if self.duration_ms is not None:
            out["duration_ms"] = self.duration_ms
        if self.package is not None:
            out["package"] = self.package
        if self.activity is not None:
            out["activity"] = self.activity
        if self.reason is not None:
            out["reason"] = self.reason
        if self.category is not None:
            out["category"] = self.category
        if self.function_name is not None:
            out["function_name"] = self.function_name
        if self.app_package is not None:
            out["app_package"] = self.app_package
        if self.kind == "app_function":
            out["params"] = dict(self.params)
        if self.thought is not None:
            out["thought"] = self.thought
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))


@dataclass(frozen=True)
class ValidatedAction:
    action: Action
    target_node: UINode | None = None
    resolved_point: tuple[int, int] | None = None
    resolved_swipe: tuple[tuple[int, int], tuple[int, int]] | None = None


def parse_action_json(raw: str | dict[str, Any]) -> Action:
    """Parse and strictly validate raw JSON text or dict into a canonical `Action`."""
    obj = _extract_json_object(raw) if isinstance(raw, str) else raw
    if not isinstance(obj, dict):
        raise ActionValidationError("Action payload must be a JSON object")

    kind_val = obj.get("kind")
    action_val = obj.get("action")
    if kind_val is not None and action_val is not None and kind_val != action_val:
        raise ActionValidationError("Conflicting 'kind' and 'action' fields")
    kind = kind_val if kind_val is not None else action_val
    if not isinstance(kind, str) or kind not in ACTION_KINDS:
        raise ActionValidationError(f"Unsupported action kind: {kind!r}")

    allowed = _ALLOWED_KEYS_BY_KIND[kind]
    unknown_keys = set(obj.keys()) - allowed
    if unknown_keys:
        raise ActionValidationError(f"Unexpected fields for action '{kind}': {sorted(unknown_keys)}")

    thought = obj.get("thought")
    if thought is not None and not isinstance(thought, str):
        raise ActionValidationError("'thought' must be a string")

    ref = obj.get("ref")
    if ref is not None and (not isinstance(ref, str) or not ref.strip()):
        raise ActionValidationError("'ref' must be a non-empty string")
    node_id = obj.get("node_id")
    if node_id is not None and (not isinstance(node_id, str) or not node_id.strip()):
        raise ActionValidationError("'node_id' must be a non-empty string")
    label = obj.get("label")
    if label is not None and (not isinstance(label, str) or not label.strip()):
        raise ActionValidationError("'label' must be a non-empty string")

    x = obj.get("x")
    y = obj.get("y")
    if (x is None) != (y is None):
        raise ActionValidationError("'x' and 'y' must be provided together")
    if x is not None and (not _is_strict_int(x) or not _is_strict_int(y)):
        raise ActionValidationError("'x' and 'y' must be integers")

    if kind in ("tap", "long_press"):
        if ref is None and node_id is None and x is None:
            raise ActionValidationError(f"'{kind}' requires 'ref', 'node_id', or ('x', 'y')")
        duration_ms: int | None = None
        if kind == "long_press":
            raw_dur = obj.get("duration_ms", 800)
            if not _is_strict_int(raw_dur) or not (100 <= raw_dur <= 5000):
                raise ActionValidationError("'long_press' duration_ms must be an integer in 100..5000")
            duration_ms = raw_dur
        return Action(
            kind=kind,
            ref=ref.strip() if ref else None,
            node_id=node_id.strip() if node_id else None,
            label=label.strip() if label else None,
            x=x,
            y=y,
            duration_ms=duration_ms,
            thought=thought,
        )

    if kind == "type":
        text = obj.get("text")
        if not isinstance(text, str) or len(text) == 0 or len(text) > 2000:
            raise ActionValidationError("'type' requires non-empty string 'text' (1..2000 chars)")
        if "\x00" in text:
            raise ActionValidationError("'type' text must not contain NUL bytes")
        if ref is None and node_id is None and x is None:
            raise ActionValidationError("'type' requires target 'ref', 'node_id', or ('x', 'y')")
        clear_first = obj.get("clear_first", True)
        if not isinstance(clear_first, bool):
            raise ActionValidationError("'clear_first' must be boolean")
        return Action(
            kind="type",
            ref=ref.strip() if ref else None,
            node_id=node_id.strip() if node_id else None,
            label=label.strip() if label else None,
            x=x,
            y=y,
            text=text,
            clear_first=clear_first,
            thought=thought,
        )

    if kind == "swipe":
        duration_ms = obj.get("duration_ms", 300)
        if not _is_strict_int(duration_ms) or not (50 <= duration_ms <= 5000):
            raise ActionValidationError("'swipe' duration_ms must be an integer in 50..5000")
        direction = obj.get("direction")
        start_pt = obj.get("from", obj.get("start"))
        end_pt = obj.get("to", obj.get("end"))
        if start_pt is None and "start_x" in obj:
            start_pt = [obj.get("start_x"), obj.get("start_y")]
        if end_pt is None and "end_x" in obj:
            end_pt = [obj.get("end_x"), obj.get("end_y")]

        parsed_start: tuple[int, int] | None = None
        parsed_end: tuple[int, int] | None = None
        if start_pt is not None or end_pt is not None:
            if (
                not isinstance(start_pt, (list, tuple))
                or len(start_pt) != 2
                or not all(_is_strict_int(v) for v in start_pt)
            ):
                raise ActionValidationError("'swipe' start/'from' must be [x, y] integers")
            if (
                not isinstance(end_pt, (list, tuple))
                or len(end_pt) != 2
                or not all(_is_strict_int(v) for v in end_pt)
            ):
                raise ActionValidationError("'swipe' end/'to' must be [x, y] integers")
            parsed_start = (start_pt[0], start_pt[1])
            parsed_end = (end_pt[0], end_pt[1])
        elif direction is not None:
            if not isinstance(direction, str) or direction.lower() not in _SWIPE_DIRECTIONS:
                raise ActionValidationError("'swipe' direction must be one of up/down/left/right")
            direction = direction.lower()
        else:
            raise ActionValidationError("'swipe' requires ('from', 'to') coordinates or 'direction'")

        return Action(
            kind="swipe",
            ref=ref.strip() if ref else None,
            start=parsed_start,
            end=parsed_end,
            direction=direction,
            duration_ms=duration_ms,
            thought=thought,
        )

    if kind in ("back", "home"):
        return Action(kind=kind, thought=thought)

    if kind == "open_app":
        pkg = obj.get("package")
        if not isinstance(pkg, str) or not _PACKAGE_RE.fullmatch(pkg.strip()):
            raise ActionValidationError(f"'open_app' requires valid Android package name, got {pkg!r}")
        activity = obj.get("activity")
        if activity is not None and (not isinstance(activity, str) or not activity.strip()):
            raise ActionValidationError("'open_app' activity must be a non-empty string")
        return Action(
            kind="open_app",
            package=pkg.strip(),
            activity=activity.strip() if activity else None,
            thought=thought,
        )

    if kind == "wait":
        raw_ms = obj.get("duration_ms", obj.get("ms", 1000))
        if not _is_strict_int(raw_ms) or not (1 <= raw_ms <= 30000):
            raise ActionValidationError("'wait' requires integer duration_ms/ms in 1..30000")
        return Action(kind="wait", duration_ms=raw_ms, thought=thought)

    if kind == "done":
        reason = obj.get("reason", obj.get("summary", ""))
        if not isinstance(reason, str):
            raise ActionValidationError("'done' reason/summary must be a string")
        return Action(kind="done", reason=reason.strip(), thought=thought)

    if kind == "abstain":
        reason = obj.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ActionValidationError("'abstain' requires a non-empty 'reason'")
        category = obj.get("category")
        if category is not None and (not isinstance(category, str) or not category.strip()):
            raise ActionValidationError("'abstain' category must be a non-empty string")
        return Action(
            kind="abstain",
            reason=reason.strip(),
            category=category.strip() if category else "policy_abstain",
            thought=thought,
        )

    # kind == "app_function"
    fn_name = obj.get("function_name")
    if not isinstance(fn_name, str) or not _FUNCTION_NAME_RE.fullmatch(fn_name.strip()):
        raise ActionValidationError(f"'app_function' requires valid function_name, got {fn_name!r}")
    app_pkg = obj.get("app_package")
    if app_pkg is not None:
        if not isinstance(app_pkg, str) or not _PACKAGE_RE.fullmatch(app_pkg.strip()):
            raise ActionValidationError(f"'app_function' invalid app_package: {app_pkg!r}")
        app_pkg = app_pkg.strip()
    params = obj.get("params", {})
    if not isinstance(params, dict):
        raise ActionValidationError("'app_function' params must be a JSON object")
    if not _check_depth(params, MAX_PARAMS_DEPTH):
        raise ActionValidationError(f"'app_function' params nesting exceeds limit ({MAX_PARAMS_DEPTH})")
    return Action(
        kind="app_function",
        function_name=fn_name.strip(),
        app_package=app_pkg,
        params=dict(params),
        thought=thought,
    )


def _screen_bounds(observation: Observation, device_spec: dict[str, Any] | None) -> tuple[int, int]:
    if device_spec and isinstance(device_spec.get("resolution"), dict):
        res = device_spec["resolution"]
        w = res.get("width")
        h = res.get("height")
        if _is_strict_int(w) and _is_strict_int(h) and w > 0 and h > 0:
            return (w, h)
    return observation.screen_size


def _check_point_in_bounds(x: int, y: int, width: int, height: int, label: str = "point") -> None:
    if x < 0 or x > width or y < 0 or y > height:
        raise ActionValidationError(
            f"Out-of-bounds {label} ({x}, {y}) for screen {width}x{height}"
        )


def validate_action(
    action: Action,
    observation: Observation,
    device_spec: dict[str, Any] | None = None,
) -> ValidatedAction:
    """Validate an Action against the current Observation and device bounds (fail-closed).

    Enforces the same schema/range invariants as `parse_action_json` for
    directly-constructed Actions (defense in depth: backends may bypass parsing).
    """
    if not isinstance(action, Action) or action.kind not in ACTION_KINDS:
        raise ActionValidationError("Invalid Action instance")

    # Schema/range parity with parse_action_json for directly-constructed Actions.
    if action.kind == "wait" and action.duration_ms is not None:
        if not _is_strict_int(action.duration_ms) or not (1 <= action.duration_ms <= 30000):
            raise ActionValidationError("'wait' duration_ms must be an integer in 1..30000")
    if action.kind == "long_press" and action.duration_ms is not None:
        if not _is_strict_int(action.duration_ms) or not (100 <= action.duration_ms <= 5000):
            raise ActionValidationError("'long_press' duration_ms must be an integer in 100..5000")
    if action.kind == "swipe" and action.duration_ms is not None:
        if not _is_strict_int(action.duration_ms) or not (50 <= action.duration_ms <= 5000):
            raise ActionValidationError("'swipe' duration_ms must be an integer in 50..5000")
    if action.kind == "type":
        if not isinstance(action.text, str) or len(action.text) == 0 or len(action.text) > 2000:
            raise ActionValidationError("'type' requires non-empty string 'text' (1..2000 chars)")
        if "\x00" in action.text:
            raise ActionValidationError("'type' text must not contain NUL bytes")
    if action.kind == "open_app":
        if (
            not isinstance(action.package, str)
            or not _PACKAGE_RE.fullmatch(action.package.strip())
        ):
            raise ActionValidationError(f"'open_app' requires valid Android package name, got {action.package!r}")
    if action.kind == "app_function":
        if not isinstance(action.function_name, str) or not action.function_name.strip():
            raise ActionValidationError("'app_function' requires a non-empty function_name")
        if not isinstance(action.params, dict) or not _check_depth(action.params, MAX_PARAMS_DEPTH):
            raise ActionValidationError("'app_function' params must be a JSON object within depth limit")
    for pt_name, pt in (("start", action.start), ("end", action.end)):
        if pt is not None:
            if (
                not isinstance(pt, (list, tuple))
                or len(pt) != 2
                or not all(_is_strict_int(v) for v in pt)
            ):
                raise ActionValidationError(f"'swipe' {pt_name} must be [x, y] integers")
    if (action.x is None) != (action.y is None):
        raise ActionValidationError("'x' and 'y' must be provided together")
    if action.x is not None and (not _is_strict_int(action.x) or not _is_strict_int(action.y)):
        raise ActionValidationError("'x' and 'y' must be integers")

    width, height = _screen_bounds(observation, device_spec)
    target_node: UINode | None = None

    if action.ref is not None:
        target_node = observation.find_by_ref(action.ref)
        if target_node is None:
            raise ActionValidationError(f"Unresolved ref '{action.ref}' in current observation")
    elif action.node_id is not None:
        target_node = observation.find_by_id(action.node_id)
        if target_node is None:
            raise ActionValidationError(f"Unresolved node_id '{action.node_id}' in current observation")

    if target_node is not None and not target_node.enabled:
        raise ActionValidationError(f"Target node '{target_node.ref or target_node.id}' is disabled")

    if action.kind in ("tap", "long_press", "type"):
        if action.x is not None and action.y is not None:
            pt = (action.x, action.y)
        elif target_node is not None:
            pt = tap_point(target_node)
        else:
            raise ActionValidationError(f"'{action.kind}' could not resolve target coordinates")
        _check_point_in_bounds(pt[0], pt[1], width, height, label=action.kind)

        if action.kind == "type" and target_node is not None:
            if not (target_node.editable or target_node.focusable):
                raise ActionValidationError(
                    f"Target node '{target_node.ref or target_node.id}' is not editable/focusable"
                )
        return ValidatedAction(action=action, target_node=target_node, resolved_point=pt)

    if action.kind == "swipe":
        if action.start is not None and action.end is not None:
            s_pt, e_pt = action.start, action.end
        elif action.direction is not None:
            if target_node is not None:
                l, t, r, b = target_node.bounds
            else:
                l, t, r, b = (0, 0, width, height)
            cx = (l + r) // 2
            cy = (t + b) // 2
            dx = max(1, (r - l) // 3)
            dy = max(1, (b - t) // 3)
            if action.direction == "up":
                s_pt, e_pt = (cx, min(b, cy + dy)), (cx, max(t, cy - dy))
            elif action.direction == "down":
                s_pt, e_pt = (cx, max(t, cy - dy)), (cx, min(b, cy + dy))
            elif action.direction == "left":
                s_pt, e_pt = (min(r, cx + dx), cy), (max(l, cx - dx), cy)
            else:  # right
                s_pt, e_pt = (max(l, cx - dx), cy), (min(r, cx + dx), cy)
        else:
            raise ActionValidationError("'swipe' missing coordinates and direction")

        _check_point_in_bounds(s_pt[0], s_pt[1], width, height, label="swipe.from")
        _check_point_in_bounds(e_pt[0], e_pt[1], width, height, label="swipe.to")
        return ValidatedAction(action=action, target_node=target_node, resolved_swipe=(s_pt, e_pt))

    return ValidatedAction(action=action, target_node=target_node)
