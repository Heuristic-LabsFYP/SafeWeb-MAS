"""What the Acting Agent has already seen and tried, worked out from its history by code.

The model sees one screen at a time and forgets the others. In recorded runs it scrolled up and
down past the control it needed until its steps ran out, and searched again and again for text
that had already found nothing. These functions give it back what the history shows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from urllib.parse import urlsplit

from safeweb_mas.schema import Observation, Step

MAX_SEEN = 8
MAX_SEARCHES = 5
COMMON_LABEL = 4  # a word in more labels than this tells nothing apart

_LABEL = re.compile(
    r"^\s*(?:\[[\w-]+\] )?(\w+) '((?:[^'\\\n]|\\.|'(?!,|[ \t]*$| \w+=))+)'", re.MULTILINE
)
_WORD = re.compile(r"[a-z]{4,}")
_COMMON = frozenset(["with", "from", "that", "this", "them", "into", "your", "have", "which"])
_NOTHING = re.compile(
    r"no match(?:es|ing results?)\b|no results\b|produced no results|nothing found|"
    r"could(?:n['\u2019]t| not) find any\b",
    re.IGNORECASE,
)
# A label with an apostrophe in it is printed in double quotes.
_DOUBLE_QUOTED = re.compile(r'^\s*(?:\[[\w-]+\] )?\w+ "([^"\n]*)"', re.MULTILINE)
_SEARCH_BOX = re.compile(
    r"^\s*(\[[\w-]+\] (?:searchbox|textbox|combobox) '[^'\n]*(?:search|filter)[^'\n]*')",
    re.IGNORECASE | re.MULTILINE,
)
_NEXT = re.compile(r"^\s*(\[[\w-]+\] link '(?:Next|Go to next page)[^'\n]*')", re.MULTILINE)


def page_of(url: str) -> str:
    """A page's address without its fragment."""
    return urlsplit(url)._replace(fragment="").geturl()


def words(text: str) -> set[str]:
    return {w.removesuffix("s") for w in _WORD.findall(text.lower()) if w not in _COMMON}


def finds_nothing(page: Observation) -> bool:
    tree = page.axtree_text
    labels = [label for _, label in _LABEL.findall(tree)] + _DOUBLE_QUOTED.findall(tree)
    return any(map(_NOTHING.search, labels))


def _this_visit(history: tuple[Step, ...], url: str) -> list[Observation]:
    """The screens of the current page since the agent last came to it."""
    screens: list[Observation] = []
    for step in reversed(history):
        if page_of(step.observation.url) != page_of(url):
            break
        screens.append(step.observation)
    return screens


def seen_elsewhere(
    history: tuple[Step, ...], page: Observation, about: str
) -> list[tuple[str, int]]:
    """Texts that share a word with ``about`` and were on another screen of the current page.

    Each comes with how far it is from the current screen in pixels, negative when above."""
    if page.scroll is None:
        return []
    here = {label for _, label in _LABEL.findall(page.axtree_text)}
    found: dict[str, int] = {}
    for screen in _this_visit(history, page.url):
        if screen.scroll is None or screen.scroll.top == page.scroll.top:
            continue
        for _, label in _LABEL.findall(screen.axtree_text):
            if label not in here:
                found.setdefault(label, screen.scroll.top - page.scroll.top)
    wanted = words(about)
    # A word that most labels share ("template" on a page of templates) tells nothing apart.
    everywhere = [words(label) for label in (*found, *here)]
    telling = {w for w in wanted if sum(w in ws for ws in everywhere) <= COMMON_LABEL}
    scored = [(len(words(label) & telling), label, d) for label, d in found.items()]
    scored = sorted((s for s in scored if s[0]), key=lambda s: (-s[0], len(s[1])))
    return [(label[:120], distance) for _, label, distance in scored[:MAX_SEEN]]


def render_seen(seen: Iterable[tuple[str, int]]) -> str:
    return "\n".join(
        f"- {json.dumps(label, ensure_ascii=False)}: about {abs(d)}px "
        f"{'further down, scroll down' if d > 0 else 'further up, scroll up'}"
        for label, d in seen
    )


def empty_searches(history: tuple[Step, ...], times: int = 1) -> list[str]:
    """Texts that found nothing at least ``times`` times, and never found anything.

    A person who has already been added is not suggested a second time, so text that found
    something once is not reported when it later finds nothing."""
    empty: dict[str, int] = {}
    found: set[str] = set()
    shown: dict[str, str] = {}
    for step in history:
        r = step.result
        typed = [str(c.args.get("text")) for c in step.subskill.calls if c.primitive == "type"]
        if r is None or not r.ok or not typed or not typed[-1].strip():
            continue
        key = _same(typed[-1])
        shown.setdefault(key, typed[-1].strip())
        if finds_nothing(r.post_observation):
            empty[key] = empty.get(key, 0) + 1
        else:
            found.add(key)
    return [shown[k] for k, n in empty.items() if n >= times and k not in found][-MAX_SEARCHES:]


def _same(text: str) -> str:
    return " ".join(text.lower().split())


def same_search(text: str, searches: Iterable[str]) -> bool:
    return _same(text) in {_same(s) for s in searches}


def searches_note(searches: list[str], page: Observation) -> str:
    listed = ", ".join(json.dumps(s, ensure_ascii=False) for s in searches)
    note = (
        f"These searches found nothing: {listed}. The task may describe the item in other words "
        "than its name. Do not enter them again, and do not use them as a name."
    )
    if finds_nothing(page):
        note += (
            " The list is empty now because of what is in its search box: type one single word "
            "there instead, or open the page that lists every entry, then choose an entry you see."
        )
    return note


def circling(
    history: tuple[Step, ...], page: Observation, direction: object, limit: int
) -> str | None:
    """Why scrolling once more is pointless, if it already was ``limit`` times from this screen."""
    done = [
        s
        for s in history
        if s.result is not None
        and s.observation.url == page.url
        and s.observation.axtree_text == page.axtree_text
        and len(s.subskill.calls) == 1
        and s.subskill.calls[0].primitive == "scroll"
        and s.subskill.calls[0].args.get("direction") == direction
    ]
    if len(done) < limit:
        return None
    note = (
        f"you already scrolled {direction} from this same screen in steps "
        f"{', '.join(str(s.index + 1) for s in done)}. You are going round in circles, so it "
        "will not be executed. You have seen this part of the page: use a control on this screen"
    )
    ways = [m.group(1) for rx in (_SEARCH_BOX, _NEXT) if (m := rx.search(page.axtree_text))]
    if ways:
        note += ", for example " + " or ".join(ways)
    return note + ", or go to another page."
