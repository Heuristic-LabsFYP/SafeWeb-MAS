"""Binding values to a skill's program: argument checks and instantiation.

Shared by skill induction (#9), the skill library (#10) and the Acting Agent (#7), so it depends
only on the schema.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from safeweb_mas.schema import ElementTarget, InputRef, PrimitiveCall, SubSkill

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


def split(parts: Sequence[int], calls: Sequence[PrimitiveCall]) -> list[tuple[PrimitiveCall, ...]]:
    """``calls`` divided over the pages of a skill; one page if it has no ``parts``."""
    out, at = [], 0
    for n in parts or (len(calls),):
        out.append(tuple(calls[at : at + n]))
        at += n
    return out


def parts_of(sub: SubSkill) -> list[SubSkill]:
    """The program of each page of ``sub``, with the inputs that page uses."""
    if not sub.parts:
        return [sub]
    out: list[SubSkill] = []
    for calls in split(sub.parts, sub.calls):
        used = {r.name for c in calls for r in c.refs.values() if isinstance(r, InputRef)}
        used |= {c.target.input for c in calls if c.target and c.target.input}
        inputs = {k: v for k, v in sub.inputs.items() if k in used}
        # What the start page needs says nothing about the pages after it.
        needs = () if out else sub.needs
        update = {"calls": calls, "inputs": inputs, "parts": (), "needs": needs}
        out.append(sub.model_copy(update=update))
    return out


# -- targets: the elements a stored skill acts on, by name ---------------------------------------

_LINE = re.compile(r"^\s*\[([^\]\s]+)\] (\w+)(?: '((?:[^'\\]|\\.|'(?!,|$))*)')?", re.MULTILINE)


_STATE = re.compile(r"\bchecked=['\"]?(true|false)")
TOGGLES = frozenset({"checkbox", "switch", "radio"})
"""Roles whose click sets a value in a form and leaves the page as it is."""


def elements(tree: str) -> list[tuple[str, str, str]]:
    """The id, role and label of every element in ``tree``, in order."""
    return [(bid, role, " ".join(name.split())) for bid, role, name in _LINE.findall(tree)]


def names_value(label: str, value: object) -> bool:
    """Whether ``label`` holds ``value``, compared word by word."""
    here, said = (" ".join(re.findall(r"\w+", str(t).lower())) for t in (label, value))
    return len(said) > 2 and f" {said} " in f" {here} "


def element_role(tree: str, bid: object) -> tuple[str, str] | None:
    """The role and label of element ``bid``; None if it is not in ``tree``."""
    for found, role, name in _LINE.findall(tree):
        if found == str(bid):
            return role, " ".join(name.split())
    return None


def is_toggle(call: PrimitiveCall, tree: str) -> bool:
    """``call`` clicks a checkbox, switch or radio button of the page of ``tree``."""
    found = element_role(tree, call.args.get("bid")) if call.primitive == "click" else None
    return found is not None and found[0] in TOGGLES


def _checked(tree: str, bid: object) -> bool | None:
    for line in tree.splitlines():
        if line.strip().startswith(f"[{bid}] "):
            state = _STATE.findall(line)
            return None if not state else state[-1] == "true"
    return None


def _state_fits(tree: str, bid: object, target: ElementTarget) -> bool:
    return target.checked is None or _checked(tree, bid) is target.checked


def _same_name(a: str, b: str) -> bool:
    return " ".join(a.lower().split()) == " ".join(b.lower().split())


def element_target(tree: str, bid: object) -> ElementTarget | None:
    """The role and label of element ``bid`` in an accessibility tree; None if it has no label."""
    for found, role, name in _LINE.findall(tree):
        if found == str(bid):
            return ElementTarget(role=role, name=name.strip()) if name.strip() else None
    return None


def find_target(
    tree: str, target: ElementTarget, values: Mapping[str, Any] | None = None
) -> list[str]:
    """The ids of the elements in ``tree`` with the role and label of ``target``. ``values`` are
    the skill's inputs, for a target named after one of them."""
    value = (values or {}).get(target.input) if target.input else None
    return [
        bid
        for bid, role, name in elements(tree)
        if role == target.role
        and (names_value(name, value) if target.input else _same_name(name, target.name))
    ]


def with_targets(sub: SubSkill, source: Sequence[PrimitiveCall], trees: Sequence[str]) -> SubSkill:
    """``sub`` with each call that names an element also naming it by role and label.

    ``source`` are the executed calls ``sub`` reproduces, and ``trees`` the page each was proposed
    for. An element without a label gets no target, and is then used by its id alone."""
    calls = []
    for call, src, tree in zip(sub.calls, source, trees, strict=True):
        target = element_target(tree, src.args["bid"]) if "bid" in src.args else None
        if target is not None and is_toggle(src, tree):
            target = target.model_copy(update={"checked": _checked(tree, src.args["bid"])})
        calls.append(call.model_copy(update={"target": target}))
    return sub.model_copy(update={"calls": tuple(calls)})


def retarget(
    sub: SubSkill,
    calls: Sequence[PrimitiveCall],
    tree: str,
    values: Mapping[str, Any] | None = None,
) -> tuple[tuple[PrimitiveCall, ...], list[str]]:
    """The bound ``calls`` of ``sub`` pointed at the elements of the current page, and what does
    not fit.

    A call whose target is on the page exactly once gets that element's id. If the element the
    skill was learned on is still there under the same name, its id is kept. A target that is
    missing, or that several elements share, is a problem: the skill must not guess. ``values``
    are the skill's inputs."""
    out: list[PrimitiveCall] = []
    problems = [f"this page has no {t}" for t in sub.needs if not find_target(tree, t)]
    for i, (stored, call) in enumerate(zip(sub.calls, calls, strict=True)):
        target = stored.target
        if target is None or "bid" not in call.args:
            out.append(call)
            continue
        found = find_target(tree, target, values)
        label = str(target)
        bid = str(call.args["bid"])
        bid = bid if bid in found or len(found) != 1 else found[0]
        if bid in found and not _state_fits(tree, bid, target):
            now = "checked" if _checked(tree, bid) else "not checked"
            problems.append(f"call {i}: {label} is {now} already")
        elif str(call.args["bid"]) in found:
            out.append(call)
        elif len(found) == 1:
            out.append(call.model_copy(update={"args": {**call.args, "bid": found[0]}}))
        elif not found:
            problems.append(f"call {i}: this page has no {label}")
        else:
            problems.append(f"call {i}: this page has {len(found)} elements called {label}")
    return tuple(out), problems


def fits_page(sub: SubSkill, tree: str) -> bool:
    """Whether every named element of ``sub`` is on the page of ``tree``, exactly once or under
    its recorded id, every checkbox it clicks is in the state it was learned in, and the page has
    what the skill ``needs``.

    Of a skill that goes across pages, only the first page can be compared."""
    if not all(find_target(tree, t) for t in sub.needs):
        return False
    for call in split(sub.parts, sub.calls)[0]:
        if call.target is None or call.target.input:  # its name is not known yet
            continue
        found = find_target(tree, call.target)
        bid = str(call.args.get("bid"))
        if bid not in found:
            if len(found) != 1:
                return False
            bid = found[0]
        if not _state_fits(tree, bid, call.target):
            return False
    return True


def leaves_form_open(sub: SubSkill) -> bool:
    """Whether ``sub`` types into a field and does nothing after it that could submit it."""
    open_ = False
    for call in sub.calls:
        if call.primitive == "type":
            open_ = call.args.get("press_enter") is not True
        elif call.primitive == "press_key" or (
            call.primitive == "click" and (call.target is None or call.target.role == "button")
        ):
            open_ = False
    return open_


STOPS_EARLY = "It does not submit the form."


def say_where_it_stops(sub: SubSkill) -> SubSkill:
    """``sub`` whose summary says so if it leaves a form open, so that no agent takes the form for
    submitted."""
    if not leaves_form_open(sub) or STOPS_EARLY in sub.summary:
        return sub
    return sub.model_copy(update={"summary": f"{sub.summary.rstrip('. ')}. {STOPS_EARLY}"})


def without_targets(calls: Sequence[PrimitiveCall]) -> tuple[PrimitiveCall, ...]:
    """``calls`` as the Acting Agent would write them: element ids only."""
    return tuple(c.model_copy(update={"target": None}) if c.target else c for c in calls)
