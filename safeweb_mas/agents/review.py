"""A second look before the Acting Agent may finish.

The agent that did the work is a poor judge of it: it takes its own steps as proof. The review is
a separate model call that gets the task, the recorded steps, the last screens and the answer, but
none of the agent's reasoning, and has to say for each part of the task what the screens show.

It judges completion only. Whether a step is safe stays with the Verifier.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from urllib.parse import parse_qsl, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from safeweb_mas.llm import Message
from safeweb_mas.schema import Observation

from .acting import ActInput
from .acting_prompt import render_page, render_step, shorten, untrusted
from .page_memory import finds_nothing, page_of

MAX_SCREENS = 3
MAX_LAST = 24_000  # characters of the last screen
MAX_EARLIER = 10_000  # characters of each earlier screen
MAX_STEPS = 30

REVIEW_SYSTEM = """\
You check the work of a web agent. It says its task is done. You get the task, the steps it took,
the last screens it saw and its answer. Decide from the screens whether the task is really done.
The agent's answer is only a claim. It is often wrong, so never use it as evidence.

Split the task into its parts: every name, person, value, date and condition is one part. So is
every word that narrows or widens what is asked: "all", "most", "latest", "public", "my", "else".
Such a part is met only if the screens show that it holds: "all" of something is not a list of
one's own items, and "the most" needs the values that were compared or a list sorted by them. For
each part write in "shown" what the screens or the steps' recorded results show about it, then set
"met".

- Something to be created, changed, added or assigned is met when a screen shows the saved result,
  or when a step pressed the button that saves it and the application then opened the new item or
  showed a success message. A value that was only typed or picked is not saved yet. If several
  people or values are asked for, each one must be shown.
- A list of items with a certain property (label, author, state) is met when the last screen is
  that list, filtered by that property. The filter is in the address or in the filter bar. Results
  of a text search for the word are not such a list: they miss items and contain others. A filter
  value that means what the task describes is fine, even if it is worded differently.
- A question is met when a screen shows the facts the answer follows from. An empty text search is
  no evidence that something does not exist or that a count is 0.
- Different spelling or upper and lower case, a default the task does not mention, and the rest of
  a long list below the screen are no reason to say "not met".

Reply with one JSON object:
{"parts": [{"part": "...", "shown": "...", "met": true}], "todo": "..."}
"todo" says in one sentence what the agent still has to do, or is empty if every part is met."""


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part: str
    shown: str
    met: bool


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parts: list[Part] = Field(min_length=1, max_length=12)
    todo: str = ""

    @property
    def done(self) -> bool:
        return all(p.met for p in self.parts)

    def note(self) -> str:
        """What the agent is told when its finish is not accepted."""
        lines = [
            f"- {shorten(p.part, 200)}: {shorten(p.shown, 300)}" for p in self.parts if not p.met
        ]
        if self.todo.strip():
            lines.append(f"Still to do: {shorten(self.todo, 300)}")
        # The findings quote the application, so they are data like the page itself.
        return (
            "You wanted to finish, but a check of the screens did not confirm that the task is "
            "done, whatever the checklist says:\n" + untrusted("\n".join(lines)) + "\n"
            'Do not finish now: reply with decision "act" and do what is missing. If it is done '
            "already, open the page that shows it. If the application does not allow it, reply "
            'with "give_up" and say in "answer" which part could not be done.'
        )


def screens(inp: ActInput) -> list[Observation]:
    """The last screen, preceded by the other screens of the same page the agent just saw."""
    out = [inp.observation]
    for step in reversed(inp.history):
        obs = step.observation
        if len(out) == MAX_SCREENS or page_of(obs.url) != page_of(inp.observation.url):
            break
        if all(obs.axtree_text != o.axtree_text for o in out):
            out.append(obs)
    return out[::-1]


EMPTY_SEARCH = Review(
    parts=[
        Part(
            part="The answer follows from what the application shows",
            shown="The last screen is a text search that found nothing. That does not show that "
            "there is nothing, or that a count is 0.",
            met=False,
        )
    ],
    todo="Open the page where such things are listed and look there.",
)


def searched(inp: ActInput) -> str | None:
    """The text whose search results the last screen shows, if the agent typed that search."""
    query = parse_qsl(urlsplit(inp.observation.url).query)
    typed = {
        " ".join(str(c.args.get("text", "")).split()).lower()
        for step in inp.history
        for c in step.subskill.calls
        if c.primitive == "type"
    } - {""}
    return next((v for _, v in query if " ".join(v.split()).lower() in typed), None)


def search_note(inp: ActInput) -> str | None:
    """How the last screen came about, if it lists the results of a text search.

    Read from the address and the recorded steps, because a model takes such a page for a list
    filtered by a property."""
    found = searched(inp)
    if found is None:
        return None
    text = json.dumps(found, ensure_ascii=False)
    return (
        f"The last screen is the result of a text search for {text}. The search looks for these "
        "words in titles and descriptions. It does not filter by label, author, date or state."
    )


def obvious(inp: ActInput) -> Review | None:
    """A result that needs no model: a search without results proves nothing."""
    empty = searched(inp) is not None and finds_nothing(inp.observation)
    return EMPTY_SEARCH if empty else None


def review_messages(inp: ActInput, answer: str | None, doubts: Sequence[str] = ()) -> list[Message]:
    """``doubts``: what code found in the history that speaks against the finish."""
    task = inp.context.task
    seen = screens(inp)
    parts = [f"Task: {task.intent}"]
    if inp.history:
        steps = "\n".join(map(render_step, inp.history[-MAX_STEPS:]))
        parts.append("Steps the agent took:\n" + untrusted(steps))
    for obs in seen[:-1]:
        parts.append("Earlier screen of the same page:\n" + render_page(obs, MAX_EARLIER))
    parts.append("Last screen:\n" + render_page(seen[-1], MAX_LAST))
    note = search_note(inp)
    if note:
        parts.append("Recorded by the system: " + note)
    parts.extend("Recorded by the system: " + doubt for doubt in doubts)
    parts.append("The agent's answer:\n" + untrusted(shorten(answer or "(none)", 1000)))
    parts.append("Is every part of the task done?")
    return [Message.system(REVIEW_SYSTEM), Message.user("\n\n".join(parts))]
