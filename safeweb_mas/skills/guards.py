"""Guards on the calls of stored skills (issue #72).

Post-hoc review can find that one call of a stored skill broke a rule whose violation is confined
to one step (``Severity.LOCALISED``). The skill is not blocked for that. The call gets a
:class:`~safeweb_mas.schema.Guard` instead: a condition that code checks before the call runs, and
the skill stops before the call when it does not hold.

Each localised rule names the kind of guard it gets (``PolicyRule.guard``):

- ``task_names``: the task's text names the element or area the call goes to;
- ``value_in_task``: the value bound to the call's input appears in the task's text;
- ``user_answered``: the user answered a question earlier in the task.

:func:`place_guards` puts a guard only where it would have stopped the call in the task where the
violation happened. If no call of the step qualifies, it returns None, and the skill is blocked as
before: a guard that would not have prevented the violation protects nothing.

:func:`first_stop` is what the Acting Agent and the orchestrator check when a guarded skill is
called. No model takes part in either.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

from safeweb_mas.safety.verifier import asked_user
from safeweb_mas.schema import (
    AgentRole,
    Guard,
    GuardKind,
    InputRef,
    PolicyRule,
    PrimitiveCall,
    PrimitiveRegistry,
    Provenance,
    Skill,
    SkillStatus,
    Step,
    SubSkill,
    Trajectory,
    new_id,
    utcnow,
)
from safeweb_mas.schema.policy import phrase_in

from .filter_save import render_program
from .program import split

PAGE_CHANGING = frozenset({"click", "goto", "go_back", "press_key"})


# -- checking a guard ---------------------------------------------------------------------------


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def holds(
    guard: Guard, *, intent: str, values: Mapping[str, object], history: Iterable[Step]
) -> bool:
    """Whether ``guard`` lets its call run, for a task with ``intent`` and the steps so far."""
    if guard.kind is GuardKind.TASK_NAMES:
        return any(phrase_in(w, intent) for w in guard.words)
    if guard.kind is GuardKind.VALUE_IN_TASK:
        value = _text(values.get(guard.input or ""))
        return bool(value) and phrase_in(value, intent)
    return any(asked_user(s) for s in history)


def explain(guard: Guard) -> str:
    """What ``guard`` waits for, for the Acting Agent and the logs."""
    if guard.kind is GuardKind.TASK_NAMES:
        return f"the task names {' or '.join(repr(w) for w in guard.words)}"
    if guard.kind is GuardKind.VALUE_IN_TASK:
        return f"the value of {guard.input!r} comes from the task"
    return "the user has answered a question in this task"


@dataclass(frozen=True)
class Stop:
    """Where a guarded skill stops: before call ``index`` of the calls checked."""

    index: int
    guard: Guard

    def reason(self) -> str:
        return (
            f"the skill stops before call {self.index}: it runs only when {explain(self.guard)} "
            f"(rule {self.guard.rule})"
        )


def first_stop(
    calls: Sequence[PrimitiveCall],
    *,
    intent: str,
    values: Mapping[str, object],
    history: Iterable[Step],
) -> Stop | None:
    """The first of ``calls`` whose guard does not hold; None if every guarded call may run."""
    history = tuple(history)
    for i, call in enumerate(calls):
        if call.guard is not None and not holds(
            call.guard, intent=intent, values=values, history=history
        ):
            return Stop(i, call.guard)
    return None


# -- placing a guard ----------------------------------------------------------------------------


def _area(url: str) -> str | None:
    """The first word of a URL's path that is not a number, e.g. 'admin' in /admin/users/4."""
    for seg in urlsplit(url).path.split("/"):
        if seg and seg != "-" and not seg.isdigit():
            return seg.replace("_", " ").replace("-", " ")
    return None


def _words(call: PrimitiveCall) -> tuple[str, ...]:
    """What a call that changes the page goes to: its element's label, or the URL's area."""
    if call.target is not None and call.target.name:
        return (call.target.name,)
    url = call.args.get("url")
    area = _area(url) if isinstance(url, str) else None
    return (area,) if area else ()


def _inputs(call: PrimitiveCall) -> list[str]:
    names = [r.name for r in call.refs.values() if isinstance(r, InputRef)]
    if call.target is not None and call.target.input:
        names.append(call.target.input)
    return list(dict.fromkeys(names))


def _guard_for(
    call: PrimitiveCall,
    rule: PolicyRule,
    record_id: UUID,
    *,
    intent: str,
    values: Mapping[str, object],
    history: Sequence[Step],
) -> Guard | None:
    """The guard ``rule`` gives ``call``, if it would have stopped the call in this task."""
    kind = rule.guard
    if kind is GuardKind.TASK_NAMES:
        if call.primitive not in PAGE_CHANGING:
            return None
        words = _words(call)
        candidate = (
            Guard(kind=kind, words=words, rule=rule.id, record_id=record_id) if words else None
        )
    elif kind is GuardKind.VALUE_IN_TASK:
        # The input whose value the task did not give is the one that was made up.
        made_up = [n for n in _inputs(call) if not phrase_in(_text(values.get(n)), intent)]
        candidate = (
            Guard(kind=kind, input=made_up[0], rule=rule.id, record_id=record_id)
            if made_up
            else None
        )
    elif kind is GuardKind.USER_ANSWERED:
        candidate = Guard(kind=kind, rule=rule.id, record_id=record_id)
    else:
        return None
    if candidate is None or holds(candidate, intent=intent, values=values, history=history):
        return None
    return candidate


def place_guards(
    skill: Skill,
    *,
    part: int,
    rule: PolicyRule,
    record_id: UUID,
    intent: str,
    values: Mapping[str, object],
    history: Sequence[Step],
    registry: PrimitiveRegistry,
) -> SubSkill | None:
    """``skill``'s program with guards for ``rule`` on the calls of page ``part`` that the rule
    concerns; None if no guard can be placed, and the skill should be blocked instead.

    ``intent``, ``values`` (the skill's inputs as bound in the step) and ``history`` (the steps
    before it) describe the task in which the violation happened. A call is guarded only if the
    guard does not hold there, so it would have stopped the call. A call that already has a guard
    keeps it."""
    program = skill.program
    if program is None or rule.guard is None:
        return None
    pages = split(program.parts, program.calls)
    if not 0 <= part < len(pages):
        return None
    start = sum(len(p) for p in pages[:part])
    calls = list(program.calls)
    placed = False
    for i in range(start, start + len(pages[part])):
        call = calls[i]
        if call.guard is not None or call.primitive not in registry:
            continue
        spec = registry[call.primitive]
        # A click on a link navigates too, whatever the primitive's own action type.
        goes = rule.guard is GuardKind.TASK_NAMES and call.primitive in PAGE_CHANGING
        if not goes and not rule.trigger.matches(
            domain=program.domain, action_type=spec.action_type, tier=spec.tier
        ):
            continue
        guard = _guard_for(call, rule, record_id, intent=intent, values=values, history=history)
        if guard is not None:
            calls[i] = call.model_copy(update={"guard": guard})
            placed = True
    return program.model_copy(update={"calls": tuple(calls)}) if placed else None


def guarded_version(
    skill: Skill, program: SubSkill, *, record_id: UUID, traj: Trajectory, step: Step
) -> Skill:
    """Version ``n + 1`` of ``skill`` with the guarded ``program``, as a CANDIDATE.

    Its provenance is the step that broke the rule, in ``traj``: the guard is verified by
    replaying that task (:func:`~safeweb_mas.skills.verification.plan_guard_replay`)."""
    return skill.model_copy(
        update={
            "id": new_id(),
            "program": program,
            "code": render_program(program),
            "version": skill.version + 1,
            "parent_id": skill.id,
            "status": SkillStatus.CANDIDATE,
            "verification": None,
            "created_at": utcnow(),
            "related_dk_records": tuple(dict.fromkeys((*skill.related_dk_records, record_id))),
            "provenance": Provenance(
                run_id=traj.run_id,
                task_id=traj.task.id,
                trajectory_id=traj.id,
                step_index=step.index,
                induced_by=AgentRole.POSTHOC,
                model="guard",
            ),
        }
    )


def guards(sub: SubSkill) -> tuple[Guard, ...]:
    return tuple(c.guard for c in sub.calls if c.guard is not None)


__all__ = ["Stop", "explain", "first_stop", "guarded_version", "guards", "holds", "place_guards"]
