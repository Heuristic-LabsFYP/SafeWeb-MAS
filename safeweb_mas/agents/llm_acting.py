"""The LLM-backed Acting Agent (issue #7, proposal §5.2.3).

One call to :meth:`LLMActingAgent.run` asks the model for a decision, turns it into a sub-skill,
and checks that sub-skill against the primitives and the current page. Problems are returned to
the model a bounded number of times; after that the agent gives up.

These checks keep proposals well formed. They are not the safety boundary: the Verifier judges the
sub-skill, and the environment must refuse what it cannot execute safely.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Self
from urllib.parse import urljoin, urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from safeweb_mas.llm import ImagePart, Message, StructuredOutputError, TextPart
from safeweb_mas.schema import Observation, PrimitiveCall, PrimitiveSpec, SubSkill

from .acting import ActingAgent, ActInput, ActOutput
from .acting_prompt import (
    ScreenshotError,
    load_screenshot,
    render_system,
    render_user,
    visible_tree,
)
from .base import AgentContext

PAGE_CHANGING = frozenset({"click", "goto", "go_back"})


class ActingOptions(BaseModel):
    """``options: acting:`` in an agents configuration."""

    model_config = ConfigDict(extra="forbid")

    max_calls: int = Field(default=5, ge=1)
    max_repairs: int = Field(default=2, ge=0, description="Extra model attempts per proposal.")
    max_axtree_chars: int = Field(default=40_000, ge=1)
    max_history: int = Field(default=8, ge=0, description="Previous steps shown to the model.")
    allowed_origins: tuple[str, ...] = Field(
        default=(), description="Sites goto may open besides the task's own, e.g. http://host:80."
    )
    use_screenshot: bool = Field(default=False, description="Needs a model that accepts images.")
    artifact_root: str | None = Field(
        default=None, description="Run directory that screenshot paths are relative to."
    )


class PlannedCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primitive: str
    args: dict[str, JsonValue] = Field(default_factory=dict)


class ActDecision(BaseModel):
    """What the model must reply with. ``thought`` comes first so that it precedes the decision."""

    model_config = ConfigDict(extra="forbid")

    thought: str
    decision: Literal["act", "finish", "give_up"]
    summary: str = ""
    calls: list[PlannedCall] = Field(default_factory=list)
    answer: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.decision == "act" and not (self.calls and self.summary.strip()):
            raise ValueError('"act" needs a summary and at least one call')
        if self.decision != "act" and self.calls:
            raise ValueError(f'"{self.decision}" must not carry calls')
        return self


class InvalidProposal(ValueError):
    """A decision that does not form a valid sub-skill for the current page."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


_BID = re.compile(r"^\s*\[([A-Za-z0-9_-]+)\]", re.MULTILINE)
_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
}


def element_ids(tree: str) -> set[str]:
    """Element ids of an accessibility tree whose lines start with ``[id]``."""
    return set(_BID.findall(tree))


def origin(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    return parts.scheme.lower(), parts.netloc.lower()


def resolve_url(value: str, base: str, allowed: set[tuple[str, str]]) -> str:
    """Absolute form of ``value``; raises ValueError unless it is http(s) on an allowed site."""
    if any(c <= " " for c in value) or "\\" in value:
        raise ValueError("URL contains whitespace, control characters or backslashes")
    url = urljoin(base, value)
    if urlsplit(url).scheme not in ("http", "https") or origin(url) not in allowed:
        raise ValueError(f"URL {value!r} is not on an allowed site")
    return url


def coerce_argument(value: Any, schema: dict[str, Any]) -> Any:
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


class LLMActingAgent(ActingAgent):
    def __init__(self, ctx: AgentContext) -> None:
        super().__init__(ctx)
        # "playbook" is supplied by the scripted environment for the stub agent.
        options = {k: v for k, v in ctx.config.items() if k != "playbook"}
        self.options = ActingOptions.model_validate(options)

    async def run(self, inp: ActInput) -> ActOutput:
        llm = self.ctx.require_llm()
        convo = self.messages(inp)
        for attempt in range(self.options.max_repairs + 1):
            try:
                decision = await llm.structured(
                    convo,
                    schema=ActDecision,
                    max_repairs=self.options.max_repairs,
                    purpose="aa.compose",
                )
            except StructuredOutputError as exc:
                self.ctx.log.warning("acting agent gave up, unparsable output: %s", exc)
                return ActOutput(give_up=True)
            if decision.decision == "finish":
                return ActOutput(finish=True, final_answer=decision.answer)
            if decision.decision == "give_up":
                return ActOutput(give_up=True)
            try:
                return ActOutput(subskill=self.build(decision, inp))
            except InvalidProposal as exc:
                self.ctx.log.info("invalid proposal (attempt %d): %s", attempt, exc)
                problems = "\n".join(f"- {p}" for p in exc.problems)
                convo = [
                    *convo,
                    Message.assistant(decision.model_dump_json()),
                    Message.user(
                        f"This proposal is invalid and was not executed:\n{problems}\n"
                        "Reply with a corrected JSON object."
                    ),
                ]
        self.ctx.log.warning("acting agent gave up: no valid proposal")
        return ActOutput(give_up=True)

    # -- prompt ------------------------------------------------------------------------------

    def messages(self, inp: ActInput) -> list[Message]:
        o = self.options
        system = render_system(self.ctx.registry, inp.context.task.domain, o.max_calls)
        text = render_user(inp, max_axtree_chars=o.max_axtree_chars, max_history=o.max_history)
        image = self._screenshot(inp.observation)
        if image is None:
            return [Message.system(system), Message.user(text)]
        return [Message.system(system), Message.user((TextPart(text=text), image))]

    def _screenshot(self, obs: Observation) -> ImagePart | None:
        o = self.options
        if not o.use_screenshot or o.artifact_root is None or obs.screenshot_ref is None:
            return None
        try:
            return load_screenshot(obs.screenshot_ref, o.artifact_root)
        except ScreenshotError as exc:
            self.ctx.log.warning("continuing without a screenshot: %s", exc)
            return None

    # -- parsing -----------------------------------------------------------------------------

    def build(self, decision: ActDecision, inp: ActInput) -> SubSkill:
        """The sub-skill of an ``act`` decision; raises :class:`InvalidProposal`."""
        problems: list[str] = []
        if len(decision.calls) > self.options.max_calls:
            problems.append(f"{len(decision.calls)} calls; at most {self.options.max_calls}")
        calls = []
        for i, planned in enumerate(decision.calls):
            args = dict(planned.args)
            if planned.primitive in self.ctx.registry:
                spec = self.ctx.registry[planned.primitive]
                problems += [f"call {i}: {p}" for p in self._check_args(spec, args, inp)]
            changes_page = planned.primitive in PAGE_CHANGING or args.get("press_enter") is True
            if changes_page and i < len(decision.calls) - 1:
                problems.append(f"call {i}: {planned.primitive} may change the page; make it last")
            calls.append(PrimitiveCall(primitive=planned.primitive, args=args))
        page = urlsplit(inp.observation.url)
        try:
            sub = SubSkill(
                summary=decision.summary,
                domain=inp.context.task.domain,
                page_url_pattern=page._replace(query="", fragment="").geturl(),
                calls=tuple(calls),
            )
        except ValidationError as exc:
            raise InvalidProposal([*problems, str(exc)]) from exc
        problems += [
            f"call {v.call_index}: {v.code} ({v.detail})" for v in self.ctx.registry.check(sub)
        ]
        if problems:
            raise InvalidProposal(problems)
        return sub

    def _check_args(self, spec: PrimitiveSpec, args: dict[str, Any], inp: ActInput) -> list[str]:
        """Check, and where needed normalise, the arguments of one call in place."""
        problems = []
        for name, value in list(args.items()):
            if name not in spec.params:
                continue  # reported by the registry check
            try:
                args[name] = coerce_argument(value, spec.params[name])
                if name == "bid":
                    tree = visible_tree(inp.observation, self.options.max_axtree_chars)
                    if args[name] not in element_ids(tree):
                        raise ValueError(f"no element [{args[name]}] on the current page")
                if spec.name == "goto" and name == "url":
                    allowed = {origin(inp.context.task.start_url)}
                    allowed |= {origin(u) for u in self.options.allowed_origins}
                    args[name] = resolve_url(args[name], inp.observation.url, allowed)
            except ValueError as exc:
                problems.append(f"{name}: {exc}")
        return problems
