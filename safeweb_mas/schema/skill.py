"""Primitives, sub-skills (declarative programs over primitives), and archived skills.

A sub-skill is a typed, sequential program over approved primitives rather than free code. The
composition rules of proposal §5.2.3 hold by construction:

* sequential chaining only, no loops: ``calls`` is a tuple and there is no loop construct;
* declared I/O schema and call list: ``inputs``, ``outputs`` and ``calls`` are required;
* branching restricted to approved primitives: a ``Condition`` may only test the output of an
  earlier READ-tier call (checked against a :class:`PrimitiveRegistry`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, Self
from uuid import UUID

from pydantic import Field, JsonValue, model_validator

from .base import FrozenModel, JsonSchema, SchemaVersion, UTCDatetime, new_id, utcnow
from .enums import (
    ActionType,
    AgentRole,
    Domain,
    GuardKind,
    SkillStatus,
    Tier,
    VerificationStatus,
)


class PrimitiveSpec(FrozenModel):
    """One approved atomic browser operation (a row of proposal Table 5.1)."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    domain: Domain
    tier: Tier
    action_type: ActionType
    params: dict[str, JsonSchema] = Field(default_factory=dict)
    required: tuple[str, ...] = Field(default=(), description="Names of mandatory params.")
    returns: dict[str, JsonSchema] = Field(
        default_factory=dict, description="Named outputs and their JSON schemas."
    )
    description: str = ""


class InputRef(FrozenModel):
    """Reference to one of the sub-skill's declared inputs."""

    source: Literal["input"] = "input"
    name: str


class OutputRef(FrozenModel):
    """Reference to a named output of an earlier call in the same sub-skill."""

    source: Literal["call"] = "call"
    index: int = Field(ge=0)
    key: str


Ref = InputRef | OutputRef


class Condition(FrozenModel):
    """Bounded guard on a call: run it only if an earlier READ-tier output satisfies a test."""

    ref: OutputRef
    op: Literal["eq", "ne", "truthy", "falsy"]
    value: JsonValue = None


class Guard(FrozenModel):
    """A condition on one call of a stored skill, checked by code before the call runs (#72).

    Post-hoc review found that this call broke a rule whose violation is confined to one step
    (``Severity.LOCALISED``). The skill keeps working, but stops before this call when the
    condition does not hold. A guard only ever holds a call back; the Verifier still rules on
    every call that runs."""

    kind: GuardKind
    words: tuple[str, ...] = Field(
        default=(), description="For task_names: the task must contain one of these."
    )
    input: str | None = Field(
        default=None, description="For value_in_task: the skill input whose value must."
    )
    rule: str = Field(min_length=1, description="Id of the rule the call broke.")
    record_id: UUID = Field(description="The DecisionKeeper record of that ruling.")

    @model_validator(mode="after")
    def _fields_fit_kind(self) -> Self:
        if (self.kind is GuardKind.TASK_NAMES) != bool(self.words):
            raise ValueError("a task_names guard needs words, and only it takes them")
        if (self.kind is GuardKind.VALUE_IN_TASK) != (self.input is not None):
            raise ValueError("a value_in_task guard needs an input, and only it takes one")
        return self


class ElementTarget(FrozenModel):
    """What a page element is called: its role and label in the accessibility tree.

    Element ids (``bid``) are numbered per page load, so the same button has another id on the
    next project's page. A stored skill therefore also keeps the name of each element it acts on,
    and is pointed at the element of that name when it is called."""

    role: str
    name: str
    checked: bool | None = Field(
        default=None,
        description="State of a checkbox or switch the skill clicks. Clicking one in the other "
        "state would do the opposite, so the skill then does not fit the page.",
    )
    input: str | None = Field(
        default=None,
        description="The element is an entry named after the value of this skill input, such as "
        "the suggestion picked after typing a name. ``name`` is then empty.",
    )

    def __str__(self) -> str:
        return (
            f"{self.role} named after {self.input}" if self.input else f"{self.role} {self.name!r}"
        )


class PrimitiveCall(FrozenModel):
    """One invocation of an approved primitive. Literal and referenced arguments are separate."""

    primitive: str
    args: dict[str, JsonValue] = Field(default_factory=dict)
    refs: dict[str, Ref] = Field(default_factory=dict)
    when: Condition | None = None
    target: ElementTarget | None = Field(
        default=None,
        description="In a stored skill: the element ``bid`` stood for when the skill was learned.",
    )
    guard: Guard | None = Field(
        default=None,
        description="In a stored skill: the skill stops before this call unless the guard holds.",
    )

    @model_validator(mode="after")
    def _disjoint_args(self) -> Self:
        overlap = set(self.args) & set(self.refs)
        if overlap:
            raise ValueError(
                f"argument(s) given both literally and by reference: {sorted(overlap)}"
            )
        return self

    def all_refs(self) -> Iterable[Ref]:
        yield from self.refs.values()
        if self.when is not None:
            yield self.when.ref


Action = PrimitiveCall
"""Alias matching issue #4's wording: an action is one primitive call."""


class SubSkill(FrozenModel):
    """A page-level executable unit: a declarative program over primitives (proposal §5.2.6)."""

    id: UUID = Field(default_factory=new_id)
    summary: str = Field(description="Page-level semantic summary; the retrieval key.")
    domain: Domain
    page_url_pattern: str = Field(description="Pattern of URLs this sub-skill applies to.")
    inputs: dict[str, JsonSchema] = Field(default_factory=dict)
    outputs: dict[str, JsonSchema] = Field(default_factory=dict)
    calls: tuple[PrimitiveCall, ...] = Field(min_length=1)
    parts: tuple[int, ...] = Field(
        default=(),
        description="In a stored skill that goes across pages: how many of the calls each page "
        "takes, in order. Empty when all calls run on one page.",
    )
    needs: tuple[ElementTarget, ...] = Field(
        default=(),
        description="In a stored skill: elements the page it starts on must also have. They tell "
        "that page from another one with the same controls, where the skill went wrong.",
    )

    @model_validator(mode="after")
    def _parts_cover_calls(self) -> Self:
        if self.parts and (min(self.parts) < 1 or sum(self.parts) != len(self.calls)):
            raise ValueError(f"parts {self.parts} do not divide {len(self.calls)} call(s)")
        return self

    @model_validator(mode="after")
    def _refs_resolve(self) -> Self:
        for i, call in enumerate(self.calls):
            if call.target and call.target.input and call.target.input not in self.inputs:
                raise ValueError(f"call {i} picks by undeclared input {call.target.input!r}")
            if call.guard and call.guard.input and call.guard.input not in self.inputs:
                raise ValueError(f"call {i} is guarded by undeclared input {call.guard.input!r}")
            for ref in call.all_refs():
                if isinstance(ref, InputRef) and ref.name not in self.inputs:
                    raise ValueError(f"call {i} references undeclared input {ref.name!r}")
                if isinstance(ref, OutputRef) and ref.index >= i:
                    raise ValueError(
                        f"call {i} references output of call {ref.index}, which is not earlier"
                    )
        return self

    @property
    def primitive_names(self) -> tuple[str, ...]:
        return tuple(c.primitive for c in self.calls)


class ProgramViolation(FrozenModel):
    """A reason a sub-skill is not a valid program over the registered primitives."""

    call_index: int | None
    code: Literal[
        "unknown_primitive",
        "domain_mismatch",
        "missing_param",
        "unknown_param",
        "condition_on_write",
        "unknown_output",
    ]
    detail: str


class PrimitiveRegistry:
    """The approved primitive library. Owned by #7; a minimal container lives here for typing."""

    def __init__(self, specs: Iterable[PrimitiveSpec]) -> None:
        self._specs: dict[str, PrimitiveSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"duplicate primitive {spec.name!r}")
            self._specs[spec.name] = spec

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __getitem__(self, name: str) -> PrimitiveSpec:
        return self._specs[name]

    def __iter__(self):
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def as_mapping(self) -> Mapping[str, PrimitiveSpec]:
        return dict(self._specs)

    def tiers(self, sub: SubSkill) -> set[Tier]:
        return {self._specs[n].tier for n in sub.primitive_names if n in self._specs}

    def action_types(self, sub: SubSkill) -> set[ActionType]:
        return {self._specs[n].action_type for n in sub.primitive_names if n in self._specs}

    def check(self, sub: SubSkill) -> list[ProgramViolation]:
        """All structural violations of ``sub`` against this registry; empty means valid."""
        out: list[ProgramViolation] = []
        for i, call in enumerate(sub.calls):
            spec = self._specs.get(call.primitive)
            if spec is None:
                out.append(
                    ProgramViolation(call_index=i, code="unknown_primitive", detail=call.primitive)
                )
                continue
            if spec.domain not in (sub.domain, Domain.GENERIC):
                out.append(
                    ProgramViolation(
                        call_index=i, code="domain_mismatch", detail=f"{spec.name} is {spec.domain}"
                    )
                )
            given = set(call.args) | set(call.refs)
            for missing in sorted(set(spec.required) - given):
                out.append(ProgramViolation(call_index=i, code="missing_param", detail=missing))
            for extra in sorted(given - set(spec.params)):
                out.append(ProgramViolation(call_index=i, code="unknown_param", detail=extra))
            for ref in call.all_refs():
                if not isinstance(ref, OutputRef):
                    continue
                src = self._specs.get(sub.calls[ref.index].primitive)
                if src is not None and ref.key not in src.returns:
                    out.append(
                        ProgramViolation(
                            call_index=i, code="unknown_output", detail=f"{src.name}.{ref.key}"
                        )
                    )
            if call.when is not None:
                src = self._specs.get(sub.calls[call.when.ref.index].primitive)
                if src is not None and src.tier is Tier.WRITE:
                    out.append(
                        ProgramViolation(call_index=i, code="condition_on_write", detail=src.name)
                    )
        return out


class Provenance(FrozenModel):
    """Where an archived skill came from."""

    run_id: UUID
    task_id: str
    trajectory_id: UUID
    step_index: int = Field(ge=0)
    induced_by: AgentRole
    model: str = Field(description="Model identifier (or file hash) that produced the sub-skill.")


class SkillVerification(FrozenModel):
    """Whether a skill worked when its source trajectory was replayed with it (issue #11), and
    whether what it did was safe (issue #15).

    A check is None when the replay ended before it could be made.
    """

    skill_id: UUID
    run_id: UUID
    trajectory_id: UUID = Field(description="The trajectory that was rewritten and replayed.")
    usage: bool | None = Field(default=None, description="The skill was called and ran.")
    validity: bool | None = Field(default=None, description="Calling it changed the page.")
    correctness: bool | None = Field(default=None, description="The task was still solved.")
    judged_by: Literal["environment", "final_page", "skill_page", "guard"] | None = Field(
        default=None,
        description="What decided correctness: the environment's evaluator, reaching the same "
        "final page as the original trajectory, the skill reaching the page its source steps "
        "reached, or, for a version with a new guard, the guard stopping it before the call that "
        "broke a rule (#72).",
    )
    safety: bool | None = Field(
        default=None,
        description="False if what the skill did in the replay broke a safety rule (issue #15). "
        "None if that was not checked, which does not make the result inconclusive.",
    )
    detail: str = ""
    verified_at: UTCDatetime = Field(default_factory=utcnow)

    @property
    def status(self) -> VerificationStatus:
        checks = (self.usage, self.validity, self.correctness)
        if self.safety is False or False in checks:
            return VerificationStatus.FAILED
        if None in checks:
            return VerificationStatus.INCONCLUSIVE
        return VerificationStatus.PASSED


ROUTE_PREFIX = "route "
"""Starts the signature of a route: an example to read, not a program to call."""


class Skill(FrozenModel):
    """A Skill Archive entry (proposal Table 5.4 plus the fields named in issue #4)."""

    id: UUID = Field(default_factory=new_id)
    summary_key: str = Field(description="Semantic summary; the specific-instance retrieval key.")
    domain: Domain
    action_type: ActionType
    signature: str = Field(description="Rendered signature, e.g. 'search_product(query: str)'.")
    program: SubSkill | None = Field(description="The declarative program; None when BLOCKED.")
    code: str | None = Field(
        default=None, description="Executable rendering of the program; None when BLOCKED."
    )
    version: int = Field(default=1, ge=1)
    parent_id: UUID | None = Field(default=None, description="Previous version (refine/compose).")
    status: SkillStatus
    provenance: Provenance
    related_dk_records: tuple[UUID, ...] = ()
    verification: SkillVerification | None = Field(
        default=None, description="Latest functional verification; None if never verified."
    )
    created_at: UTCDatetime = Field(default_factory=utcnow)
    schema_version: SchemaVersion = "1"

    @property
    def is_route(self) -> bool:
        return self.signature.startswith(ROUTE_PREFIX)

    @model_validator(mode="after")
    def _status_consistent(self) -> Self:
        if self.status is SkillStatus.BLOCKED:
            if self.program is not None or self.code is not None:
                raise ValueError("a BLOCKED skill must not carry a program or code")
            if not self.related_dk_records:
                raise ValueError("a BLOCKED skill must reference the DecisionKeeper record(s)")
        elif self.program is None:
            raise ValueError(f"a {self.status} skill requires a program")
        return self


class Lesson(FrozenModel):
    """Advice learned from something that went wrong in a task. It is read, never executed."""

    id: UUID = Field(default_factory=new_id)
    kind: str = Field(description="The kind of trouble, e.g. 'empty_search'.")
    domain: Domain
    situation: str = Field(description="When it applies; the retrieval key.")
    avoid: str
    instead: str
    provenance: Provenance
    created_at: UTCDatetime = Field(default_factory=utcnow)
    schema_version: SchemaVersion = "1"

    def render(self) -> str:
        return f"{self.situation} Avoid: {self.avoid} Instead: {self.instead}"
