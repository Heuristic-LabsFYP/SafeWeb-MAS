"""The LLM-backed Acting Agent (issue #7, proposal §5.2.3).

One call to :meth:`LLMActingAgent.run` asks the model for a decision, turns it into a sub-skill,
and checks that sub-skill against the primitives and the current page. Problems are returned to
the model a bounded number of times; after that the agent gives up.

These checks keep proposals well formed. They are not the safety boundary: the Verifier judges the
sub-skill, and the environment must refuse what it cannot execute safely.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal, Self
from urllib.parse import urljoin, urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from safeweb_mas.llm import ImagePart, Message, StructuredOutputError, TextPart
from safeweb_mas.schema import Observation, PrimitiveCall, PrimitiveSpec, Step, SubSkill
from safeweb_mas.skills.program import coerce_argument, instantiate

from .acting import ActingAgent, ActInput, ActOutput
from .acting_prompt import (
    ScreenshotError,
    load_screenshot,
    render_system,
    render_user,
    skill_menu,
    visible_tree,
)
from .base import AgentContext

PAGE_CHANGING = frozenset({"click", "goto", "go_back"})
ASK = "ask_user"
REPEATABLE = frozenset({"scroll"})  # scrolling down a long page repeats legitimately
ENTERS = frozenset({"type", "select"})  # calls that put values into a form


def page_of(url: str) -> str:
    """A page's address without its fragment."""
    return urlsplit(url)._replace(fragment="").geturl()


def unsubmitted(history: tuple[Step, ...], current_url: str) -> Step | None:
    """The last step that entered values into a form whose page has not been left since.

    Submitting a form usually opens another page (the created item, the saved file). While the
    agent is still on the page where it typed, what it typed may not have been submitted."""
    pending: Step | None = None
    for step in history:
        r = step.result
        if r is None or not r.ok:
            continue
        here = page_of(step.observation.url)
        left = page_of(r.post_observation.url) != here
        if any(c.primitive in ENTERS for c in step.subskill.calls):
            pending = None if left else step
        elif pending is not None and page_of(r.post_observation.url) != page_of(
            pending.observation.url
        ):
            pending = None
    if pending is not None and page_of(current_url) != page_of(pending.observation.url):
        return None
    return pending


def unsubmitted_note(step: Step) -> str:
    return (
        f"You entered values into a form in step {step.index + 1} and are still on that page, "
        "so they may not have been submitted. If the task needs them saved, submit the form "
        'with its button (for example "Save changes", "Create", "Commit changes") and '
        "check that the page shows the result. If they were saved, or nothing needed saving, "
        "reply with your finish again."
    )


def loop_key(url: str, calls) -> str:
    """What a step did, and from where: its page (without fragment) and its calls."""
    return json.dumps(
        [page_of(url), [[c.primitive, c.args] for c in calls]], sort_keys=True, ensure_ascii=False
    )


class ActingOptions(BaseModel):
    """``options: acting:`` in an agents configuration."""

    model_config = ConfigDict(extra="forbid")

    max_calls: int = Field(default=5, ge=1)
    max_repairs: int = Field(default=2, ge=0, description="Extra model attempts per proposal.")
    max_axtree_chars: int = Field(default=40_000, ge=1)
    max_history: int = Field(default=8, ge=0, description="Previous steps shown to the model.")
    max_repeats: int = Field(
        default=2,
        ge=1,
        description=(
            "How often the same calls may be executed from the same page within the last "
            "repeat_window steps; one more is rejected as a loop. Scrolling is exempt."
        ),
    )
    repeat_window: int = Field(default=8, ge=1)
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


def first_sentence(text: str, limit: int = 200) -> str:
    """The first sentence of ``text``, at most ``limit`` characters; empty if there is none."""
    text = " ".join(text.split())
    m = re.search(r"(?<=[.!?])\s", text)
    sentence = text[: m.start()] if m else text
    return sentence if len(sentence) <= limit else sentence[: limit - 1].rstrip() + "…"


class ActDecision(BaseModel):
    """What the model must reply with. ``thought`` comes first so that it precedes the decision."""

    model_config = ConfigDict(extra="forbid")

    thought: str
    decision: Literal["act", "finish", "give_up"]
    summary: str = ""
    calls: list[PlannedCall] = Field(default_factory=list)
    skill: str | None = Field(default=None, description="A listed skill to call instead of calls.")
    skill_args: dict[str, JsonValue] = Field(default_factory=dict)
    answer: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.decision == "act":
            if not self.summary.strip():
                # Models often leave the summary out; their own reasoning says the same thing.
                self.summary = first_sentence(self.thought)
            if not self.summary or bool(self.calls) == (self.skill is not None):
                raise ValueError('"act" needs a summary and either calls or a skill, not both')
        elif self.calls or self.skill is not None:
            raise ValueError(f'"{self.decision}" must not carry calls or a skill')
        return self


class InvalidProposal(ValueError):
    """A decision that does not form a valid sub-skill for the current page."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


_BID = re.compile(r"^\s*\[([A-Za-z0-9_-]+)\]", re.MULTILINE)


def element_ids(tree: str) -> set[str]:
    """Element ids of an accessibility tree whose lines start with ``[id]``."""
    return set(_BID.findall(tree))


_BRACKETED = re.compile(r"\[\s*([A-Za-z0-9_-]+)\s*\]")


def plain_bid(value: Any) -> Any:
    """An element id as the page lists it: ``"[394]"`` and ``" 394 "`` become ``"394"``.

    Models often copy the brackets the accessibility tree prints around ids."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    m = _BRACKETED.fullmatch(text)
    return m.group(1) if m else text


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


class LLMActingAgent(ActingAgent):
    def __init__(self, ctx: AgentContext) -> None:
        super().__init__(ctx)
        # "playbook" is supplied by the scripted environment for the stub agent.
        options = {k: v for k, v in ctx.config.items() if k != "playbook"}
        self.options = ActingOptions.model_validate(options)

    async def run(self, inp: ActInput) -> ActOutput:
        llm = self.ctx.require_llm()
        convo = self.messages(inp)
        repairs, checked = 0, False
        while repairs <= self.options.max_repairs:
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
                pending = None if checked else unsubmitted(inp.history, inp.observation.url)
                if pending is not None:
                    # Asked once per turn: a second finish is accepted.
                    checked = True
                    convo = [
                        *convo,
                        Message.assistant(decision.model_dump_json()),
                        Message.user(unsubmitted_note(pending)),
                    ]
                    continue
                return ActOutput(finish=True, final_answer=decision.answer)
            if decision.decision == "give_up":
                return ActOutput(give_up=True, final_answer=decision.answer)
            try:
                return ActOutput(subskill=self.build(decision, inp))
            except InvalidProposal as exc:
                self.ctx.log.info("invalid proposal (attempt %d): %s", repairs, exc)
                repairs += 1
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
        planned_calls = (
            decision.calls if decision.skill is None else self.expand_skill(decision, inp)
        )
        problems: list[str] = []
        if len(planned_calls) > self.options.max_calls:
            problems.append(f"{len(planned_calls)} calls; at most {self.options.max_calls}")
        calls = []
        for i, planned in enumerate(planned_calls):
            args = dict(planned.args)
            if planned.primitive in self.ctx.registry:
                spec = self.ctx.registry[planned.primitive]
                problems += [f"call {i}: {p}" for p in self._check_args(spec, args, inp)]
            changes_page = planned.primitive in PAGE_CHANGING or args.get("press_enter") is True
            if changes_page and i < len(planned_calls) - 1:
                problems.append(
                    f"call {i}: {planned.primitive} may change the page, so no call may follow it "
                    f"in the same proposal. Propose only calls 0-{i} now; send the rest after "
                    "you see the resulting page"
                )
            if planned.primitive == ASK and len(planned_calls) > 1:
                problems.append(
                    f"call {i}: ask_user must be the only call of its proposal, so that you see "
                    "the user's reply before you act"
                )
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
        problems += self._loop(calls, inp)
        if problems:
            raise InvalidProposal(problems)
        return sub

    def _loop(self, calls: list[PrimitiveCall], inp: ActInput) -> list[str]:
        """A proposal already executed from this page often enough: repeating it is a loop."""
        if not calls or all(c.primitive in REPEATABLE for c in calls):
            return []
        key = loop_key(inp.observation.url, calls)
        recent = inp.history[-self.options.repeat_window :]
        done = [
            s
            for s in recent
            if s.result is not None and loop_key(s.observation.url, s.subskill.calls) == key
        ]
        if len(done) < self.options.max_repeats:
            return []
        steps = ", ".join(str(s.index + 1) for s in done)
        what = "; ".join(f"{c.primitive}({json.dumps(c.args, ensure_ascii=False)})" for c in calls)
        hint = (
            "Do not open addresses you guessed: reach the page by clicking through the site's "
            "own navigation (menus, project and item links)."
            if any(c.primitive == "goto" for c in calls)
            else "Use a different control or page, for example the item's own page."
        )
        return [
            f"you already did {what} from this page in steps {steps}, and it did not get the "
            f"task further. This is a loop and will not be executed again. {hint}"
        ]

    def expand_skill(self, decision: ActDecision, inp: ActInput) -> list[PlannedCall]:
        """The primitive calls of the skill named in ``decision``; raises InvalidProposal."""
        menu = skill_menu(inp.context, inp.observation.url)
        name = decision.skill or ""
        skill = menu.get(name)
        if skill is None or skill.program is None:
            listed = ", ".join(sorted(menu)) or "none"
            raise InvalidProposal([f"no skill {name!r} on this page; available: {listed}"])
        try:
            calls = instantiate(skill.program, decision.skill_args)
        except ValueError as exc:
            raise InvalidProposal([f"skill {name}: {exc}"]) from exc
        return [PlannedCall(primitive=c.primitive, args=dict(c.args)) for c in calls]

    def _check_args(self, spec: PrimitiveSpec, args: dict[str, Any], inp: ActInput) -> list[str]:
        """Check, and where needed normalise, the arguments of one call in place."""
        problems = []
        for name, value in list(args.items()):
            if name not in spec.params:
                continue  # reported by the registry check
            try:
                if name == "bid":
                    value = plain_bid(value)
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
