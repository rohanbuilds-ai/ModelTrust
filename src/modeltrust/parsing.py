"""Strict, fail-closed JSON and YAML parsers blocking duplicate keys, aliases, and NaN."""

from __future__ import annotations

import json
from typing import Any

import yaml

from modeltrust.errors import ModelTrustError, ReasonCode

MAX_PARSED_DEPTH = 64


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key rejected: {key!r}")
        out[key] = value
    return out


def _check_depth(obj: Any, depth: int = 0) -> None:
    if depth > MAX_PARSED_DEPTH:
        raise ValueError(f"Nesting depth exceeds maximum ({MAX_PARSED_DEPTH})")
    if isinstance(obj, dict):
        for val in obj.values():
            _check_depth(val, depth + 1)
    elif isinstance(obj, list):
        for val in obj:
            _check_depth(val, depth + 1)


def strict_parse_json(
    raw_text: str,
    *,
    error_code: ReasonCode,
    label: str,
) -> dict[str, Any]:
    """Parse a JSON object strictly (no duplicate keys, no NaN/Infinity, bounded depth)."""
    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
        _check_depth(parsed)
    except Exception as exc:
        raise ModelTrustError(error_code, f"Invalid strict JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelTrustError(error_code, f"{label} root must be a JSON object")
    return parsed


class _StrictYamlLoader(yaml.SafeLoader):
    """SafeLoader subclass that rejects YAML aliases/anchors, duplicate keys, and non-str keys."""

    def compose_node(self, parent: yaml.Node | None, index: Any) -> yaml.Node | None:
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("YAML aliases/anchors are forbidden")
        node = super().compose_node(parent, index)
        if node is not None and getattr(node, "anchor", None):
            raise yaml.YAMLError("YAML anchors are forbidden")
        return node

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise yaml.YAMLError(f"Non-string YAML mapping key rejected: {key!r}")
            if key in mapping:
                raise yaml.YAMLError(f"Duplicate YAML mapping key rejected: {key!r}")
            value = self.construct_object(value_node, deep=deep)
            mapping[key] = value
        return mapping


def strict_parse_yaml(
    raw_text: str,
    *,
    error_code: ReasonCode,
    label: str,
) -> dict[str, Any]:
    """Parse a YAML mapping strictly (no aliases/anchors, no duplicate keys, bounded depth)."""
    try:
        parsed = yaml.load(raw_text, Loader=_StrictYamlLoader)  # noqa: S506
        _check_depth(parsed)
    except Exception as exc:
        raise ModelTrustError(error_code, f"Invalid strict YAML in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelTrustError(error_code, f"{label} root must be a mapping/object")
    return parsed
