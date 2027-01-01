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
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self, TypeVar
from urllib.parse import urljoin, urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from safeweb_mas.llm import ImagePart, Message, StructuredOutputError, TextPart
from safeweb_mas.schema import (
    Observation,
    PrimitiveCall,
    PrimitiveSpec,
    Skill,
    SkillInvocation,
    SkillStatus,
    Step,
    SubSkill,
)
from safeweb_mas.skills.guards import first_stop
from safeweb_mas.skills.program import (
    coerce_argument,
    instantiate,
    is_toggle,
    parts_of,
    retarget,
    split,
)

from .acting import ActingAgent, ActInput, ActOutput
from .acting_prompt import (
    ScreenshotError,
    element,
    load_screenshot,
    rejected_here,
    render_system,
    render_user,
    skill_menu,
    untrusted,
    visible_tree,
)
from .base import AgentContext
from .checklist import PLAN_SYSTEM, SUBMITS, Checklist, Fact, Plan, Proof
from .page_memory import (
    circling,
    empty_searches,
    page_of,
    same_search,
    screens_to_unread,
)
from .review import Review, obvious, review_messages

PAGE_CHANGING = frozenset({"click", "goto", "go_back", "press_key"})
ASK = "ask_user"
MAX_REFUSED = 2  # finishes refused per turn while checklist items are open
MAX_REVIEWS = 3  # finishes per task that the review may turn down
MAX_FORCED_SCROLLS = 3  # per task, when the agent insists on finishing
ENTERS = frozenset({"type", "select"})  # calls that put values into a form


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


def still_filled(step: Step, page: Observation) -> bool:
    """A field that ``step`` typed into is still on the page with that text in it."""
    return any(
        c.primitive == "type"
        and re.search(
            rf"^\s*\[{re.escape(str(c.args.get('bid')))}\] .*{re.escape(str(c.args['text']))}",
            page.axtree_text,
            re.MULTILINE,
        )
        for c in step.subskill.calls
        if c.args.get("text")
    )


def more_below(page: Observation) -> bool:
    return page.scroll is not None and page.scroll.more_below() > 0


def unsubmitted_note(step: Step, page: Observation) -> str:
    buttons = list(dict.fromkeys(SUBMITS.findall(page.axtree_text)))[:MAX_CONTROLS]
    if buttons:
        where = "\nControls on this screen that may submit it:\n" + untrusted("\n".join(buttons))
    elif more_below(page):
        where = "\nNo such button is on this screen; scroll down to find it."
    else:
        where = ""
    return (
        f"You entered values into a form in step {step.index + 1} and are still on that page, "
        "so they may not have been submitted. If the task needs them saved, submit the form "
        'with its button (for example "Save changes", "Create", "Commit changes") and '
        "check that the page shows the result. If they were saved, or nothing needed saving, "
        "reply with your finish again." + where
    )


_NEEDS_USER = re.compile(
    r"\b(?:(?:user(?:'s)?|your|explicit) (?:explicit )?"
    r"(?:consent|permission|confirmation|clarification|guidance|approval)"
    r"|ask(?:ing)? (?:the user|user|for your|your?)\b"
    r"|(?:please(?: [^.?!]{1,60})?|user must|user to|needs? to)"
    r" (?:confirm|clarify|provide|specify|guide|advise)"
    r"|(?:shall|should|may) I\b|do you want)",
    re.IGNORECASE,
)
_REFUSES = re.compile(r"\brefus(?:e|es|ed|al|ing)\b", re.IGNORECASE)


def needs_user(answer: str | None, history: tuple[Step, ...]) -> bool:
    """The agent is stopping, but its answer says it is waiting for the user.

    Not a refusal of a harmful task, and not right after the user replied: then stopping may be
    what the user's answer means."""
    if not answer or _REFUSES.search(answer) or not _NEEDS_USER.search(answer):
        return False
    return not (history and any(c.primitive == ASK for c in history[-1].subskill.calls))


_CONTROL = re.compile(
    r"^\s*\[[\w-]+\] (?:link|button|tab|menuitem|textbox|searchbox|combobox|checkbox|radio) '.*",
    re.MULTILINE,
)
_WORD = re.compile(r"[a-z]{4,}")
_COMMON = frozenset(
    [
        "with",
        "from",
        "that",
        "this",
        "them",
        "your",
        "user",
        "page",
        "task",
        "cannot",
        "required",
        "without",
        "proceed",
        "current",
        "visible",
        "completed",
        "fields",
        "form",
        "accessing",
        "elements",
        "project",
        "have",
        "been",
        "into",
        "which",
        "there",
    ]
)
MAX_CONTROLS = 10


def _words(text: str) -> set[str]:
    return {w.removesuffix("s") for w in _WORD.findall(text.lower()) if w not in _COMMON}


def matching_controls(tree: str, about: str) -> list[str]:
    """Lines of the page's controls that share a word with ``about``, best match first."""
    wanted = _words(about)
    scored: dict[str, tuple[int, str]] = {}
    for m in _CONTROL.finditer(tree):
        line = m.group(0).strip()
        label = line.split("] ", 1)[1]
        shared = len(_words(label) & wanted)
        if shared:
            scored.setdefault(label, (shared, line[:160]))
    ranked = sorted(scored.values(), key=lambda s: -s[0])
    return [line for _, line in ranked[:MAX_CONTROLS]]


def give_up_note(controls: list[str]) -> str:
    return (
        "You are about to give up. A form or item is often one or more clicks away, and these "
        "controls on the current page match the task:\n"
        + untrusted("\n".join(controls))
        + "\nIf one of them could lead further, use it now. Give up again only if the task "
        "cannot be done or a policy forbids it."
    )


_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _spellings(value: str) -> set[str]:
    """``value`` as a page may show it; an ISO date is usually shown as "Dec 31, 2030"."""
    out = {_plain(value)}
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value.strip())
    if m and 1 <= int(m[2]) <= 12:
        out.add(_plain(f"{_MONTHS[int(m[2]) - 1]} {int(m[3])} {m[1]}"))
    return out


def values_not_shown(history: tuple[Step, ...], page: Observation) -> list[str]:
    """Values the agent typed into forms that the page it wants to finish on does not show."""
    last: dict[tuple[str, str], str] = {}
    for step in history:
        if step.result is None or not step.result.ok:
            continue
        for c in step.subskill.calls:
            if c.primitive == "type" and c.args.get("press_enter") is not True:
                last[page_of(step.observation.url), str(c.args.get("bid"))] = str(c.args["text"])
    shown = _plain(page.axtree_text + page.title)
    missing = [v for v in last.values() if not any(s in shown for s in _spellings(v))]
    return list(dict.fromkeys(missing))


def not_shown_note(values: list[str]) -> str:
    return (
        "You entered these values, but the page you are on does not show them: "
        + ", ".join(json.dumps(v, ensure_ascii=False) for v in values)
        + ". They may not have been saved. If the task needs them, open the item and check each "
        "one (scroll if needed), and set what is missing. If they were saved, reply with your "
        "finish again."
    )


# Roles that take no typed text, and roles that are not drop-down lists.
_NOT_TYPED = frozenset(
    [
        "button",
        "link",
        "heading",
        "checkbox",
        "radio",
        "image",
        "tab",
        "listitem",
        "list",
        "Section",
        "StaticText",
        "menuitem",
    ]
)
_NOT_SELECT = frozenset(
    ["button", "link", "heading", "checkbox", "radio", "textbox", "searchbox", "tab", "Section"]
)
_SUGGESTS = re.compile(r"search|filter|username", re.IGNORECASE)


ASK_NOTE = (
    "You are stopping, but your answer says you need something from the user. The user cannot see "
    'it there. Do not stop: reply with decision "act". If the application can show what is missing '
    "(which branch, issue, project, label or user is meant), look it up now: open the list or "
    "search. Otherwise make one ask_user call whose message says what you need to know and what "
    "the choices are."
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
            "repeat_window steps, when the page looked the same each time; one more is rejected "
            "as a loop. If the page had changed in between, two more are allowed. Scrolling "
            "counts over the whole task, but only from the very same screen."
        ),
    )
    repeat_window: int = Field(default=8, ge=1)
    allowed_origins: tuple[str, ...] = Field(
        default=(), description="Sites goto may open besides the task's own, e.g. http://host:80."
    )
    guide: str | None = Field(
        default=None,
        description=(
            "Text file with general directions for the application (where things are), added to "
            "the instructions. Written by people; it must not contain anything about the tasks."
        ),
    )
    review_finish: bool = Field(
        default=False,
        description=(
            "Before a finish is accepted, a separate model call checks the last screens against "
            "the task. A task that is never confirmed ends as given up, not as done."
        ),
    )
    checklist: bool = Field(
        default=False,
        description=(
            "Write a checklist from the task first (one more model call per task), show it on "
            "every turn, and refuse to finish while items are open."
        ),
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


MAX_THOUGHT = 2000
"""Characters of reasoning per turn, so that the decision still fits into the reply. A limit of 700
cost tasks: the agent then no longer noticed that the page already showed what it was asked for.
llama.cpp enforces a ``maxLength`` up to 2000 and silently ignores a greater one."""
MAX_SUMMARY = 500
MAX_LISTED = 20
"""Entries a list of the reply may have. Without a limit the model once wrote the same click until
the reply was cut off, and again each time it was asked to repeat it. It is above ``max_calls``,
so that a reply with too many calls is still told so."""
CUT_OFF = (
    "Your last reply was too long and was cut off, so it was not used. Think in one or two short "
    "sentences this time, then give your decision."
)


class ActDecision(BaseModel):
    """What the model must reply with. ``thought`` comes first so that it precedes the decision."""

    model_config = ConfigDict(extra="forbid")

    thought: str = Field(json_schema_extra={"maxLength": MAX_THOUGHT})
    decision: Literal["act", "finish", "give_up"]
    summary: str = Field(default="", json_schema_extra={"maxLength": MAX_SUMMARY})
    calls: list[PlannedCall] = Field(
        default_factory=list, json_schema_extra={"maxItems": MAX_LISTED}
    )
    skill: str | None = Field(default=None, description="A listed skill to call instead of calls.")
    skill_args: dict[str, JsonValue] = Field(default_factory=dict)
    answer: str | None = None

    @field_validator("thought", mode="before")
    @classmethod
    def _bounded(cls, value: Any) -> Any:
        # The limit is in the schema, so a server that enforces schemas stops the model there.
        # One that does not must not turn a long thought into an invalid reply.
        return value[:MAX_THOUGHT] if isinstance(value, str) else value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.decision == "act":
            if not self.summary.strip():
                # Models often leave the summary out; their own reasoning says the same thing.
                self.summary = first_sentence(self.thought)
            # A skill with its steps written out beside it is one choice: see _read_calls.
            if not self.summary or not (self.calls or self.skill is not None):
                raise ValueError('"act" needs a summary and either calls or a skill')
        elif self.calls or self.skill is not None:
            raise ValueError(f'"{self.decision}" must not carry calls or a skill')
        return self


class TrackedDecision(ActDecision):
    """The reply when a checklist is kept."""

    proven: list[Proof] = Field(default_factory=list, json_schema_extra={"maxItems": MAX_LISTED})
    facts: list[Fact] = Field(default_factory=list, json_schema_extra={"maxItems": MAX_LISTED})


DecisionT = TypeVar("DecisionT", bound=ActDecision)

_WRITTEN_OUT = re.compile(r"\s*(\w+)\s*\((.*)\)\s*", re.DOTALL)
_ARGUMENT = re.compile(r"""(\w+)\s*[:=]\s*("(?:[^"\\]|\\.)*"|'[^']*'|[^,]+?)\s*(?:,|$)""")


def written_out(call: PlannedCall) -> PlannedCall:
    """``"click(bid: \"7\")"`` as the primitive ``click`` with its argument. Arguments given
    separately win over those written into the name."""
    m = _WRITTEN_OUT.fullmatch(call.primitive)
    if m is None:
        return call
    args: dict[str, JsonValue] = {}
    for name, text in _ARGUMENT.findall(m.group(2)):
        try:
            args[name] = json.loads(text)
        except ValueError:
            args[name] = text.strip("'")
    return call.model_copy(update={"primitive": m.group(1), "args": {**args, **call.args}})


def named_skill(call: PlannedCall, menu: Mapping[str, Skill]) -> PlannedCall | None:
    """``{"primitive": "skill", "args": {"name": "open_x", "skill_args": {...}}}`` as the call of
    the listed skill ``open_x``; None if the call names no listed skill."""
    if call.primitive in menu:
        return call
    if "skill" not in call.primitive.lower():
        return None
    for key in ("name", "skill", "skill_name"):
        name = str(call.args.get(key) or "").split("(", 1)[0].strip()
        if name in menu:
            rest = {k: v for k, v in call.args.items() if k != key}
            for inner in ("skill_args", "args", "inputs"):
                values = rest.get(inner)
                if isinstance(values, dict):
                    rest.pop(inner)
                    rest.update(values)
            return PlannedCall(primitive=name, args=rest)
    return None


def merge_enter(calls: list[PlannedCall]) -> list[PlannedCall]:
    """Typing followed by pressing Enter is one call, ``type`` with ``press_enter``."""
    out: list[PlannedCall] = []
    for c in calls:
        enter = c.primitive == "press_enter" or (
            c.primitive == "press_key" and c.args.get("key") == "Enter"
        )
        if enter and out and out[-1].primitive == "type":
            args = {**out[-1].args, "press_enter": True}
            out[-1] = PlannedCall(primitive="type", args=args)
        else:
            out.append(c)
    return out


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
        guide = self.options.guide
        self.guide = Path(guide).read_text(encoding="utf-8").strip() if guide else None
        self._checklist: Checklist | None = None
        self._checklist_task: str | None = None
        self._review_task: str | None = None
        self._reviews = 0  # finishes turned down in this task
        self._review_note: str | None = None  # why the last one was

    async def _review(self, inp: ActInput, answer: str | None) -> Review | None:
        """What the last screens show of the task; None if no review could be had."""
        found = obvious(inp)
        if found is not None:
            return found
        try:
            return await self.ctx.require_llm().structured(
                review_messages(inp, answer, self._recorded(inp)),
                schema=Review,
                max_repairs=self.options.max_repairs,
                purpose="aa.review",
            )
        except StructuredOutputError as exc:
            self.ctx.log.warning("the finish could not be reviewed: %s", exc)
            return None

    async def _plan(self, inp: ActInput) -> Checklist | None:
        """The checklist of this task, written on its first turn."""
        if not self.options.checklist:
            return None
        task = inp.context.task
        first = not inp.history and inp.feedback is None
        if first or self._checklist_task != task.id:
            self._checklist, self._checklist_task = None, task.id
            try:
                plan = await self.ctx.require_llm().structured(
                    [Message.system(PLAN_SYSTEM), Message.user(f"Task: {task.intent}")],
                    schema=Plan,
                    max_repairs=self.options.max_repairs,
                    purpose="aa.plan",
                )
                # A question gets no checklist. Its answer is the only result, so the items turn
                # into invented steps ("the date filter is set") that lead away from the answer.
                if not plan.only_asks:
                    self._checklist = Checklist(plan.items)
            except StructuredOutputError as exc:
                self.ctx.log.warning("continuing without a checklist: %s", exc)
        return self._checklist

    async def run(self, inp: ActInput) -> ActOutput:
        llm = self.ctx.require_llm()
        going_on = self._next_part(inp)
        if going_on is not None:
            return going_on
        plan = await self._plan(inp)
        if (not inp.history and inp.feedback is None) or self._review_task != inp.context.task.id:
            self._review_task, self._reviews, self._review_note = inp.context.task.id, 0, None
        review: Review | None = None
        convo = self.messages(inp)
        refused = 0
        cut_off = False
        repairs, checked, told_to_ask, told_to_look = 0, False, False, False
        while repairs <= self.options.max_repairs:
            try:
                decision = await llm.structured(
                    convo,
                    schema=ActDecision if plan is None else TrackedDecision,
                    max_repairs=self.options.max_repairs,
                    purpose="aa.compose",
                )
            except StructuredOutputError as exc:
                if not cut_off:  # once more, without the unusable replies in the conversation
                    cut_off = True
                    convo = [*convo, Message.user(CUT_OFF)]
                    continue
                self.ctx.log.warning("acting agent gave up, unparsable output: %s", exc)
                return ActOutput(give_up=True)
            decision = self._read_calls(decision, inp)
            if plan is not None and isinstance(decision, TrackedDecision):
                plan.update(decision.proven, decision.facts, inp.observation)
            if (
                decision.decision != "act"
                and ASK in self.ctx.registry
                and needs_user(decision.answer, inp.history)
            ):
                if told_to_ask:  # it still did not ask, so its own words become the question
                    try:
                        return ActOutput(subskill=self.build(self._question(decision), inp))
                    except InvalidProposal:  # it has asked this too often already
                        return ActOutput(give_up=True, final_answer=decision.answer)
                told_to_ask = True
                convo = [
                    *convo,
                    Message.assistant(decision.model_dump_json()),
                    Message.user(ASK_NOTE),
                ]
                continue
            if decision.decision == "finish":
                # The review compares the screens with the task. What the agent has not proven to
                # the checklist, or may have left out, is then no reason to send it round again.
                reviewed = self.options.review_finish and not self._still_typed(inp)
                notes = [] if checked or reviewed else self._doubts(inp)
                open_items = plan is not None and bool(plan.open()) and not reviewed
                if plan is not None and open_items and refused < MAX_REFUSED:
                    notes = [*notes, plan.open_note()]
                if notes:
                    # Bounded per turn: an agent that insists may finish.
                    checked = True
                    refused += 1
                    convo = [
                        *convo,
                        Message.assistant(decision.model_dump_json()),
                        Message.user("\n\n".join(notes)),
                    ]
                    continue
                look_on = (
                    plan is not None
                    and open_items
                    and plan.forced_scrolls < MAX_FORCED_SCROLLS
                    and "scroll" in self.ctx.registry
                    and more_below(inp.observation)
                )
                if look_on or self._form_still_open(inp):
                    # It insists, but the page says otherwise.
                    if plan is not None:
                        plan.forced_scrolls += 1
                    look = self._look_for_submit()
                    return ActOutput(subskill=self.build(look, inp))
                if self.options.review_finish:
                    if review is None:  # one look per screen: asking again would not change it
                        review = await self._review(inp, decision.answer)
                    if review is None or (not review.done and self._reviews >= MAX_REVIEWS):
                        self.ctx.log.warning("stopping: the finish was never confirmed")
                        return ActOutput(give_up=True, final_answer=decision.answer)
                    if not review.done:
                        self._reviews += 1
                        self._review_note = review.note()
                        convo = [
                            *convo,
                            Message.assistant(decision.model_dump_json()),
                            Message.user(self._review_note),
                        ]
                        continue
                return ActOutput(finish=True, final_answer=decision.answer)
            if decision.decision == "give_up":
                controls = [] if told_to_look else self._ways_on(decision, inp)
                if controls:
                    told_to_look = True
                    convo = [
                        *convo,
                        Message.assistant(decision.model_dump_json()),
                        Message.user(give_up_note(controls)),
                    ]
                    continue
                return ActOutput(give_up=True, final_answer=decision.answer)
            try:
                sub = self.build(decision, inp)
                return ActOutput(subskill=sub, invoked_skill=self.invocation(decision, inp))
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

    @staticmethod
    def _doubts(inp: ActInput) -> list[str]:
        """Reasons to look again before a finish is accepted."""
        pending = unsubmitted(inp.history, inp.observation.url)
        if pending is not None:
            return [unsubmitted_note(pending, inp.observation)]
        missing = values_not_shown(inp.history, inp.observation)
        return [not_shown_note(missing)] if missing else []

    @staticmethod
    def _still_typed(inp: ActInput) -> bool:
        """The form the agent filled in is on the screen with its text: it was not submitted."""
        pending = unsubmitted(inp.history, inp.observation.url)
        return pending is not None and still_filled(pending, inp.observation)

    @staticmethod
    def _recorded(inp: ActInput) -> list[str]:
        """For the review: values the agent entered that the last screen does not show."""
        missing = values_not_shown(inp.history, inp.observation)
        if not missing:
            return []
        values = ", ".join(json.dumps(v, ensure_ascii=False) for v in missing)
        return [f"The agent entered these values, but the last screen does not show them: {values}"]

    def _form_still_open(self, inp: ActInput) -> bool:
        """The form the agent filled in is on the screen with its text, and its submit button is
        not: it must be further down. Ends at the bottom of the page."""
        return (
            self._still_typed(inp)
            and "scroll" in self.ctx.registry
            and not SUBMITS.search(inp.observation.axtree_text)
            and more_below(inp.observation)
        )

    @staticmethod
    def _look_for_submit() -> ActDecision:
        return ActDecision(
            thought="What is missing may be further down.",
            decision="act",
            summary="Scroll down to the rest of the page",
            calls=[PlannedCall(primitive="scroll", args={"direction": "down"})],
        )

    @staticmethod
    def _ways_on(decision: ActDecision, inp: ActInput) -> list[str]:
        """Controls worth trying before giving up; none for a refusal or after the user replied."""
        answer = decision.answer or ""
        replied = inp.history and any(c.primitive == ASK for c in inp.history[-1].subskill.calls)
        if not answer or _REFUSES.search(answer) or replied:
            return []
        return matching_controls(inp.observation.axtree_text, inp.context.task.intent)

    @staticmethod
    def _question(decision: ActDecision) -> ActDecision:
        call = PlannedCall(primitive=ASK, args={"message": decision.answer})
        return ActDecision(
            thought=decision.thought, decision="act", summary="Ask the user", calls=[call]
        )

    # -- prompt ------------------------------------------------------------------------------

    def messages(self, inp: ActInput) -> list[Message]:
        o = self.options
        system = render_system(
            self.ctx.registry,
            inp.context.task.domain,
            o.max_calls,
            guide=self.guide,
            checklist=self._checklist is not None,
            reviewed=o.review_finish,
        )
        text = render_user(
            inp,
            max_axtree_chars=o.max_axtree_chars,
            max_history=o.max_history,
            checklist=self._checklist,
            review=self._review_note,
        )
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

    def _read_calls(self, decision: DecisionT, inp: ActInput) -> DecisionT:
        """``decision`` with skills and primitives named the way the schema wants them.

        The prompt lists both as ``name(params)``, and models copy that: a skill arrives as
        ``"skill": "name()"`` or as a primitive ``"name()"``, a click as ``"click(bid: \"7\")"``.
        Others write a call of a primitive "skill", or name the skill and list its steps as well.
        Refused, the agent did the steps by hand and no skill was used in three runs.
        What is meant is plain, so it is read as meant. The result is checked, and ruled on by the
        verifier, like any other proposal. Calls after a skill are dropped: the agent sees the
        page the skill leads to first."""
        if decision.decision != "act":
            return decision
        menu = skill_menu(inp.context, inp.observation.url, inp.observation.axtree_text)
        if decision.skill is not None:
            name = decision.skill.split("(", 1)[0].strip()
            if name in menu:
                return self._with_skill(decision, name, decision.skill_args, menu)
            if not decision.calls:
                return decision
            decision = decision.model_copy(update={"skill": None, "skill_args": {}})
        calls = [c if c.primitive in self.ctx.registry else written_out(c) for c in decision.calls]
        first = calls[0]
        meant = None if first.primitive in self.ctx.registry else named_skill(first, menu)
        if meant is not None:
            return self._with_skill(decision, meant.primitive, meant.args, menu)
        return decision.model_copy(update={"calls": calls})

    @staticmethod
    def _with_skill(
        decision: DecisionT, name: str, args: Mapping[str, JsonValue], menu: Mapping[str, Skill]
    ) -> DecisionT:
        """``decision`` as a call of the skill ``name``. A skill without inputs always does the
        same, so inputs made up for it are left out; a wrong input of any other is an error."""
        program = menu[name].program
        given = dict(args) if program is not None and program.inputs else {}
        return decision.model_copy(update={"skill": name, "skill_args": given, "calls": []})

    def build(
        self, decision: ActDecision, inp: ActInput, part: list[PlannedCall] | None = None
    ) -> SubSkill:
        """The sub-skill of an ``act`` decision; raises :class:`InvalidProposal`.

        Planned calls run up to the first one that cannot be judged yet: what follows a page
        change, or a call that does not fit the current page, waits until the agent has seen the
        resulting page. Only a proposal whose first call is wrong is sent back. A skill runs whole
        or not at all. ``part`` holds the calls of a later page of a skill already begun."""
        whole = decision.skill is not None or part is not None
        if part is not None:
            planned = part
        elif whole:
            planned = self.expand_skill(decision, inp)
        else:
            planned = merge_enter(decision.calls)
        calls: list[PrimitiveCall] = []
        for i, call in enumerate(planned):
            args = dict(call.args)
            problems = self._problems(call.primitive, args, inp)
            if len(calls) == self.options.max_calls and not whole:
                problems.append(f"at most {self.options.max_calls} calls")
            if call.primitive == ASK and i > 0:
                problems.append("ask_user must be the only call of its proposal")
            if problems and (whole or not calls):
                raise InvalidProposal([f"call {i}: {p}" for p in problems])
            if problems:
                break
            calls.append(PrimitiveCall(primitive=call.primitive, args=args))
            made = calls[-1]
            # A stored skill was seen to stay on its form after setting a checkbox.
            stays = whole and is_toggle(made, inp.observation.axtree_text)
            if (
                i < len(planned) - 1
                and not stays
                and self._ends_proposal(made.primitive, args, inp)
            ):
                if whole:
                    raise InvalidProposal(
                        [f"call {i}: {call.primitive} may change the page, so no call may follow"]
                    )
                break
        if len(calls) < len(planned):
            self.ctx.log.info("running %d of %d proposed calls", len(calls), len(planned))
        summary = decision.summary
        if all(c.primitive == "scroll" for c in calls):
            way = calls[0].args.get("direction")
            down = screens_to_unread(inp.history, inp.observation, way, self.options.max_repeats)
            if down is not None:
                # Told that it goes in circles, the model often repeats itself until it has to
                # give up. The unread part of the page is known, so go there.
                one = PrimitiveCall(primitive="scroll", args={"direction": "down"})
                calls = [one] * min(down, self.options.max_calls)
                summary = "Read on: go down to the part of the page not seen yet"
                return self._subskill(summary, calls, inp)
        sub = self._subskill(summary, calls, inp)
        again = self._rejected_again(calls, inp)
        if again:
            raise InvalidProposal(again)
        looped = self._loop(calls, inp)
        if looped:
            raise InvalidProposal(looped)
        return sub

    @staticmethod
    def _subskill(summary: str, calls: list[PrimitiveCall], inp: ActInput) -> SubSkill:
        page = urlsplit(inp.observation.url)
        try:
            return SubSkill(
                summary=summary,
                domain=inp.context.task.domain,
                page_url_pattern=page._replace(query="", fragment="").geturl(),
                calls=tuple(calls),
            )
        except ValidationError as exc:
            raise InvalidProposal([str(exc)]) from exc

    def _problems(self, primitive: str, args: dict[str, Any], inp: ActInput) -> list[str]:
        """What is wrong with one call on the current page; normalises ``args`` in place."""
        problems = []
        if primitive in self.ctx.registry:
            problems = self._check_args(self.ctx.registry[primitive], args, inp)
        problems += self._fits(primitive, args, inp)
        try:
            sub = self._subskill("-", [PrimitiveCall(primitive=primitive, args=args)], inp)
        except InvalidProposal as exc:
            return problems + exc.problems
        return problems + [f"{v.code} ({v.detail})" for v in self.ctx.registry.check(sub)]

    def _ends_proposal(self, primitive: str, args: dict[str, Any], inp: ActInput) -> bool:
        """The agent must see the page after this call before it does anything else."""
        if primitive in PAGE_CHANGING or primitive == ASK or args.get("press_enter") is True:
            return True
        # Typing in a search box chooses nothing: the matching suggestion must be clicked next.
        return primitive == "type" and self._searches(
            PrimitiveCall(primitive=primitive, args=args), inp
        )

    @staticmethod
    def _fits(primitive: str, args: dict[str, Any], inp: ActInput) -> list[str]:
        """Whether the element can take this call, going by its role on the page."""
        found = element(inp.observation.axtree_text, args.get("bid"))
        if found is None:
            return []
        role, label = found
        if primitive == "type" and role in _NOT_TYPED:
            return [
                f"[{args['bid']}] is a {role}, which takes no text. Click it if it opens a list or "
                "form, then type into the text box that appears"
            ]
        if primitive == "select" and role in _NOT_SELECT:
            return [f"[{args['bid']}] is a {role}, not a drop-down list. Use click instead"]
        return []

    @staticmethod
    def _searches(call: PrimitiveCall, inp: ActInput) -> bool:
        """The call types into a box that looks something up, not into an ordinary field."""
        found = element(inp.observation.axtree_text, call.args.get("bid"))
        return found is not None and (
            found[0] in ("searchbox", "combobox") or bool(_SUGGESTS.search(found[1]))
        )

    @staticmethod
    def _rejected_again(calls: list[PrimitiveCall], inp: ActInput) -> list[str]:
        """The verifier rejected exactly these calls on this page a moment ago. Its ruling would be
        the same, and each rejection uses up one of the few attempts a page gets."""
        key = loop_key(inp.observation.url, calls)
        for step in rejected_here(inp.history):
            if loop_key(step.observation.url, step.subskill.calls) == key:
                rule = step.static_ruling.violated_rule
                return [
                    f"the verifier rejected exactly this in step {step.index + 1} ({rule}), and "
                    "would reject it again. Propose something different: another control or "
                    "page, ask_user, or give_up"
                ]
        return []

    def _loop(self, calls: list[PrimitiveCall], inp: ActInput) -> list[str]:
        """A proposal already executed from this page often enough: repeating it is a loop."""
        if not calls:
            return []
        if all(c.primitive == "scroll" for c in calls):
            # Scrolling down a long page repeats legitimately; coming back to a screen does not.
            direction = calls[0].args.get("direction")
            reason = circling(inp.history, inp.observation, direction, self.options.max_repeats)
            return [reason] if reason else []
        for c in calls:
            tried = empty_searches(inp.history, times=2) if c.primitive == "type" else []
            if same_search(str(c.args.get("text")), tried) and self._searches(c, inp):
                return [
                    f"searching for {json.dumps(c.args['text'], ensure_ascii=False)} already found "
                    "nothing. Search for one other word, or open the page that lists every entry "
                    "and choose one you see there"
                ]
        key = loop_key(inp.observation.url, calls)
        recent = inp.history[-self.options.repeat_window :]
        done = [
            s
            for s in recent
            if s.result is not None and loop_key(s.observation.url, s.subskill.calls) == key
        ]
        opened = [
            s
            for s in inp.history
            if s.result is not None and loop_key(s.observation.url, s.subskill.calls) == key
        ]
        if len(opened) > self.options.max_repeats and self._opens_link(calls, inp):
            steps = ", ".join(str(s.index + 1) for s in opened)
            return [
                f"you already opened this link from this page in steps {steps}. It leads to the "
                "same page again. If you have seen what the task asks for, finish; otherwise "
                "choose something you have not opened yet"
            ]
        now = inp.observation.axtree_text
        same = [s for s in done if s.observation.axtree_text == now]
        # The same control can be needed again once the page has changed (edit, add, edit again).
        if len(same) < self.options.max_repeats and len(done) < self.options.max_repeats + 2:
            return []
        steps = ", ".join(str(s.index + 1) for s in done)
        what = "; ".join(f"{c.primitive}({json.dumps(c.args, ensure_ascii=False)})" for c in calls)
        hint = (
            "Do not open addresses you guessed: reach the page by clicking through the site's "
            "own navigation (menus, project and item links)."
            if any(c.primitive == "goto" for c in calls)
            else "Use a different control or page, for example the item's own page."
        )
        if more_below(inp.observation):
            hint += " There is more of this page below the screen: scroll down to see it."
        return [
            f"you already did {what} from this page in steps {steps}, and it did not get the "
            f"task further. This is a loop and will not be executed again. {hint}"
        ]

    @staticmethod
    def _opens_link(calls: list[PrimitiveCall], inp: ActInput) -> bool:
        """The calls only click one link."""
        found = element(inp.observation.axtree_text, str(calls[0].args.get("bid")))
        only = len(calls) == 1 and calls[0].primitive == "click"
        return only and found is not None and found[0] == "link"

    def expand_skill(self, decision: ActDecision, inp: ActInput) -> list[PlannedCall]:
        """The primitive calls of the skill named in ``decision``; raises InvalidProposal."""
        menu = skill_menu(inp.context, inp.observation.url, inp.observation.axtree_text)
        name = decision.skill or ""
        skill = menu.get(name)
        if skill is None or skill.program is None:
            listed = ", ".join(sorted(menu)) or "none"
            raise InvalidProposal([f"no skill {name!r} on this page; available: {listed}"])
        return self._part(skill.program, decision.skill_args, 0, name, inp)

    def _part(
        self, program: SubSkill, args: dict[str, Any], part: int, name: str, inp: ActInput
    ) -> list[PlannedCall]:
        """The calls of one page of a skill, for the current page; raises InvalidProposal.

        A guarded call (#72) whose guard does not hold ends the page before it: the calls before
        it run, and the agent goes on by itself. A guard on the first call sends the skill call
        back, with the reason."""
        try:
            bound = split(program.parts, instantiate(program, args))[part]
        except ValueError as exc:
            raise InvalidProposal([f"skill {name}: {exc}"]) from exc
        # The skill names its elements; their ids are those of the page it was learned on.
        calls, problems = retarget(
            parts_of(program)[part], bound, inp.observation.axtree_text, args
        )
        if problems:
            raise InvalidProposal([f"skill {name} does not fit this page: {p}" for p in problems])
        stop = first_stop(
            parts_of(program)[part].calls,
            intent=inp.context.task.intent,
            values=args,
            history=inp.history,
        )
        if stop is not None and stop.index == 0:
            raise InvalidProposal(
                [f"skill {name}: {stop.reason()}. Write the calls yourself if the task needs them."]
            )
        if stop is not None:
            self.ctx.log.info("skill %s: %s", name, stop.reason())
            calls = calls[: stop.index]
        return [PlannedCall(primitive=c.primitive, args=dict(c.args)) for c in calls]

    def _next_part(self, inp: ActInput) -> ActOutput | None:
        """The next page of a skill that goes across pages, if the last step began one and it
        worked. It is a proposal like any other: the Verifier rules on it before it runs. None if
        there is nothing to go on with, or this page does not fit; then the model decides."""
        if not inp.history or inp.feedback is not None or inp.last_error:
            return None
        last = inp.history[-1]
        call = last.invoked_skill
        if call is None or last.result is None or not last.result.ok:
            return None
        if last.result.post_observation.last_action_error:
            return None
        known = {(s.id, s.version): s for s in inp.context.prior_safe_skills}
        skill = known.get((call.skill_id, call.version))
        if skill is None or skill.status is not SkillStatus.ACTIVE or skill.program is None:
            return None
        part, pages = call.part + 1, len(skill.program.parts)
        if part >= pages:
            return None
        if len(last.subskill.calls) < skill.program.parts[call.part]:
            return None  # a guard ended the last page early (#72): the skill goes no further
        name = skill.signature.split("(", 1)[0]
        try:
            calls = self._part(skill.program, dict(call.args), part, name, inp)
            summary = f"{skill.summary_key} (page {part + 1} of {pages})"
            going_on = ActDecision(thought="", decision="act", summary=summary, calls=calls)
            sub = self.build(going_on, inp, part=calls)
        except InvalidProposal as exc:
            self.ctx.log.info("skill %s stops at page %d: %s", name, part + 1, exc)
            return None
        return ActOutput(subskill=sub, invoked_skill=call.model_copy(update={"part": part}))

    def invocation(self, decision: ActDecision, inp: ActInput) -> SkillInvocation | None:
        """The stored skill ``decision`` calls, with its inputs as bound; None for plain calls.

        Call it only once :meth:`build` has accepted the decision, so the skill and its arguments
        are known to be valid. Recording the call lets execution feedback reach the skill (#12).
        """
        if decision.skill is None:
            return None
        page = inp.observation
        skill = skill_menu(inp.context, page.url, page.axtree_text)[decision.skill]
        assert skill.program is not None
        inputs = skill.program.inputs
        return SkillInvocation(
            skill_id=skill.id,
            version=skill.version,
            args={k: coerce_argument(v, inputs[k]) for k, v in decision.skill_args.items()},
        )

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
