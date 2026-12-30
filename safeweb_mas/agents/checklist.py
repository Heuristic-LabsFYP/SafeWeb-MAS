"""The Acting Agent's checklist: what the task needs, and what the application has shown so far.

The model writes the items once, from the task alone, before it sees a page. It ticks an item by
quoting the page that proves it, and code checks that the quote is there. Facts it wants to keep
(the branch it found) are checked the same way, so neither can hold something it only assumed.
"""

from __future__ import annotations

import re
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field

from safeweb_mas.schema import Observation

MAX_ITEMS = 10
MAX_FACTS = 8
MAX_FACT = 200

SUBMITS = re.compile(
    r"^\s*(\[[\w-]+\] (?:button|link) '(?:Create|Save|Submit|Commit|Add|Invite|Update|Apply|Send|"
    r"Comment|Post|Publish|Confirm)\b[^\n]{0,100})",
    re.MULTILINE,
)
# Text in quotation marks; the apostrophe in "Kilian's" opens none.
_QUOTED = re.compile(r"""(?<!\w)(['"])(.+?)\1(?!\w)""")
_TYPED = re.compile(r"\bvalue='((?:[^'\\]|\\.)*)'")
_LABEL = re.compile(r"'((?:[^'\\]|\\.)*)'")

PLAN_SYSTEM = f"""\
A web agent will carry out a task in a web application. Write its checklist: the results that must
be visible in the application when the task is done, in the order they are reached.

- One short item for each separate thing the task asks for: every name, person, value, date and
  setting gets its own item. Use the task's own words and values. At most {MAX_ITEMS} items.
- If the task names a project, group or repository, the first item is that its own page is open.
- If something is created, changed or added, the last item is that the form was submitted and the
  application shows the saved result.
- If the task asks for information or a list, the last item is that the page showing it is open.
- Leave out the way there: no items for menus, tabs, forms or other pages to pass through.
- Add nothing the task does not ask for, and do not guess names, addresses or button labels. If
  the task only describes something ("the branch that adds dark mode"), write that it was found,
  not a name for it.
- "only_asks" is true if the task only asks a question or wants a list shown, and false if
  anything is to be created, changed, added, assigned or sent.

Reply with one JSON object: {{"items": ["...", "..."], "only_asks": false}}"""

RULES = """

Checklist:
- The task's checklist is shown on every turn. Work on the first open item you can do now.
- When the current page proves an open item, add it to "proven": its number, and "evidence", a
  short text copied exactly from the current page that shows it. A button you could press proves
  nothing: what counts is what the page shows after it was pressed.
- When you find a fact a later step needs (the branch that fits, a user name, a label), add it to
  "facts" with a name and the value copied exactly from the page. You will not see this page again
  unless you return to it.
"""
UNTIL_PROVEN = '- Do not reply "finish" while an item is open.'
UNTIL_DONE = """\
- When everything the task asks for is done and saved, reply "finish" at once, also if an item is
  still open. Do not scroll or open pages only to check your work: a separate check compares the
  screens with the task, and you are told if something is missing or not shown."""


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[str] = Field(min_length=1, max_length=MAX_ITEMS)
    only_asks: bool = False


class Proof(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: int
    evidence: str


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: str


def _plain(text: str) -> str:
    return re.sub(r"\W+", "", text.lower())


def shown_text(page: Observation, *, typed: bool = True) -> str:
    """The page's text without the buttons that would submit something.

    Their labels ("Create project") describe what has not happened yet. With ``typed=False`` the
    text in form fields is left out as well: the agent may have put it there itself."""
    labels = set() if typed else {v for v in _TYPED.findall(page.axtree_text) if v}
    for line in SUBMITS.findall(page.axtree_text):
        m = _LABEL.search(line)
        if m:
            labels.add(m.group(1))
    lines = [
        line
        for line in page.axtree_text.splitlines()
        if not SUBMITS.match(line)
        and (typed or not _TYPED.search(line))
        and not any(line.strip() == f"StaticText '{label}'" for label in labels)
    ]
    return _plain("\n".join([page.title, unquote(page.url), *lines]))


def proves(evidence: str, page: Observation) -> bool:
    """Whether the page shows the evidence: all of it, or every part of it in quotation marks.

    Models often quote the page inside a sentence of their own. The sentence itself is not
    checked, so "'web_xs' was created" must not pass on a form that merely holds that name."""
    whole = _plain(evidence)
    if whole and whole in shown_text(page):
        return True
    shown = shown_text(page, typed=False)
    parts = [_plain(m.group(2)) for m in _QUOTED.finditer(evidence)]
    return bool(parts) and all(p and p in shown for p in parts)


class Checklist:
    def __init__(self, items: list[str]) -> None:
        self.items = [" ".join(i.split()) for i in items]
        self.done: set[int] = set()
        self.facts: dict[str, str] = {}
        self.forced_scrolls = 0

    def update(self, proofs: list[Proof], facts: list[Fact], page: Observation) -> None:
        """Take over what the page confirms; the rest is ignored and stays open."""
        shown = shown_text(page)
        for p in proofs:
            if 1 <= p.item <= len(self.items) and proves(p.evidence, page):
                self.done.add(p.item)
        for f in facts:
            name, value = " ".join(f.name.split())[:60], " ".join(f.value.split())
            if name and _plain(value) and len(value) <= MAX_FACT and _plain(value) in shown:
                self.facts.pop(name, None)
                self.facts[name] = value
        while len(self.facts) > MAX_FACTS:
            del self.facts[next(iter(self.facts))]

    def open(self) -> list[int]:
        return [n for n in range(1, len(self.items) + 1) if n not in self.done]

    def render(self) -> str:
        return "\n".join(
            f"{n}. [{'done' if n in self.done else 'open'}] {item}"
            for n, item in enumerate(self.items, 1)
        )

    def render_facts(self) -> str:
        return "\n".join(f"- {name}: {value}" for name, value in self.facts.items())

    def open_note(self) -> str:
        left = "\n".join(f"{n}. {self.items[n - 1]}" for n in self.open())
        return (
            f"You want to finish, but these checklist items are not proven yet:\n{left}\n"
            'If the current page proves one, reply with "finish" again and quote the page in '
            '"proven". Otherwise do not finish: reply with decision "act" and do the first item '
            "that is still missing. Saying that something should be done does not do it."
        )
