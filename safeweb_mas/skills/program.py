"""Binding values to a skill's program: argument checks and instantiation.

Shared by skill induction (#9), the skill library (#10) and the Acting Agent (#7), so it depends
only on the schema.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from safeweb_mas.schema import InputRef, PrimitiveCall, SubSkill

_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
}


def coerce_argument(value: Any, schema: Mapping[str, Any]) -> Any:
    """Check a literal against a parameter's JSON schema. Numbers become text where text is due."""
    kind = schema.get("type")
    if kind == "string" and isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    expected = _TYPES.get(kind) if isinstance(kind, str) else None
    if expected is not None and (
        not isinstance(value, expected) or (isinstance(value, bool) and kind != "boolean")
    ):
        raise ValueError(f"expected {kind}, got {value!r}")
    options = schema.get("enum")
    if options is not None and value not in options:
        raise ValueError(f"{value!r} is not one of {options}")
    return value


def bind_inputs(sub: SubSkill, source: Sequence[PrimitiveCall]) -> dict[str, Any]:
    """The input values for which ``sub`` makes exactly the ``source`` calls. Raises ValueError."""
    if [c.primitive for c in sub.calls] != [c.primitive for c in source]:
        raise ValueError("the skill's calls are not those of its source steps")
    values: dict[str, Any] = {}
    for i, (call, src) in enumerate(zip(sub.calls, source, strict=True)):
        for param, ref in call.refs.items():
            if not isinstance(ref, InputRef) or param not in src.args:
                raise ValueError(f"call {i}: no source value for {param!r}")
            if values.setdefault(ref.name, src.args[param]) != src.args[param]:
                raise ValueError(f"input {ref.name!r} stands for different source values")
    for i, (got, src) in enumerate(zip(instantiate(sub, values), source, strict=True)):
        if got != src:
            raise ValueError(f"call {i} does not reproduce its source call")
    return values


def instantiate(sub: SubSkill, values: Mapping[str, Any]) -> tuple[PrimitiveCall, ...]:
    """The concrete calls of ``sub`` with its inputs bound to ``values``.

    This is how a stored skill is called. It supports programs whose references are all inputs,
    which covers everything induction produces from the web primitives. Raises ValueError.
    """
    missing = sorted(set(sub.inputs) - set(values))
    extra = sorted(set(values) - set(sub.inputs))
    if missing or extra:
        raise ValueError(f"missing inputs {missing}, unknown inputs {extra}")
    bound = {k: coerce_argument(v, sub.inputs[k]) for k, v in values.items()}
    calls = []
    for i, call in enumerate(sub.calls):
        if call.when is not None:
            raise ValueError(f"call {i} is conditional; it needs runtime outputs")
        args = dict(call.args)
        for param, ref in call.refs.items():
            if not isinstance(ref, InputRef):
                raise ValueError(f"call {i} reads an earlier output; it needs runtime outputs")
            args[param] = bound[ref.name]
        calls.append(PrimitiveCall(primitive=call.primitive, args=args))
    return tuple(calls)
