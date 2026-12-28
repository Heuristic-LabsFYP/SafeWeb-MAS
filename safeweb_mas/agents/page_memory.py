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


MAX_EARLIER = 5000  # characters of the screens scrolled past


def scrolled_past(
    history: tuple[Step, ...], page: Observation, limit: int = MAX_EARLIER
) -> str | None:
    """What the other screens of this page showed since the agent came to it, top to bottom,
    without what is on the screen now.

    An answer often needs all of a list. Asked for the first three entries, the agent scrolled on
    and answered with those of the last screen."""
    if page.scroll is None:
        return None
    screens: dict[int, Observation] = {}
    for screen in _this_visit(history, page.url):
        if screen.scroll is not None and screen.scroll.top != page.scroll.top:
            screens.setdefault(screen.scroll.top, screen)  # the latest look at each
    known = set(_texts(page))
    out = []
    share = limit // max(1, len(screens))
    for top in sorted(screens):
        texts = [t for t in dict.fromkeys(_texts(screens[top])) if t not in known]
        known.update(texts)
        text = " | ".join(texts)
        if text:
            text = text if len(text) <= share else text[: share - 1].rstrip() + "\u2026"
            out.append(f"Screen at {top}px: {text}")
    return "\n".join(out) or None


def _texts(page: Observation) -> list[str]:
    """The texts of a screen that say something: ticks of a chart's axis do not."""
    tree = page.axtree_text
    labels = [label for _, label in _LABEL.findall(tree)] + _DOUBLE_QUOTED.findall(tree)
    return [t for t in (" ".join(x.split())[:300] for x in labels) if re.search(r"[^\W\d_]{3}", t)]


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


_EDGE = 5  # px; a page may end a little below its last screen


def _scrolls(history: tuple[Step, ...], page: Observation) -> list[Step]:
    """The steps in a row, up to now, that did nothing but scroll this page. Oldest first."""
    out: list[Step] = []
    for step in reversed(history):
        if step.result is None:
            continue  # rejected: nothing happened
        scrolls = all(c.primitive == "scroll" for c in step.subskill.calls)
        if not scrolls or page_of(step.observation.url) != page_of(page.url):
            break
        out.append(step)
    return out[::-1]


def _read_to(history: tuple[Step, ...], page: Observation) -> int | None:
    """How far down this page has been read, in pixels, while only scrolling."""
    if page.scroll is None:
        return None
    screens = [s.observation.scroll for s in _scrolls(history, page)] + [page.scroll]
    return max(s.top + s.height for s in screens if s is not None)


def reading_note(history: tuple[Step, ...], page: Observation) -> str | None:
    """What of a long page has been read, so that the agent does not go back to look again."""
    end = _read_to(history, page)
    if end is None or page.scroll is None or not _scrolls(history, page):
        return None
    if page.scroll.page_height - end > _EDGE:
        return (
            f"You have read this page down to {end}px of {page.scroll.page_height}px. What you "
            "have not seen is further down, not up."
        )
    return (
        "You have now read this whole page. Do not scroll to look for something again: use a "
        "control you saw, go to another page, or answer."
    )


def screens_to_unread(
    history: tuple[Step, ...], page: Observation, direction: object, limit: int
) -> int | None:
    """How many screens down the unread part of the page starts, if the agent is going up and
    down in place of reading on; None if its scroll is fine as it is.

    It may turn back up once, for a control it saw. Turning back again, or scrolling a
    ``limit``-th time from the same screen, while part of the page is still unread, is going in
    circles."""
    end, here = _read_to(history, page), page.scroll
    if end is None or here is None or here.height <= 0 or here.page_height - end <= _EDGE:
        return None
    steps = _scrolls(history, page)
    ways = [s.subskill.calls[0].args.get("direction") for s in steps]
    turns = sum(a == "down" and b == "up" for a, b in zip(ways, ways[1:], strict=False))
    back_again = direction == "up" and turns >= 1 and ways[-1] == "down"
    stuck = direction == "down" and circling(history, page, direction, limit) is not None
    if stuck:
        # If scrolling down does not move this page, more of it will not either.
        last = steps[-1].result if steps else None
        moved = any(
            s.result is not None
            and s.result.post_observation.scroll is not None
            and s.result.post_observation.scroll.top > here.top
            for s in steps
            if s.observation.scroll is not None and s.observation.scroll.top == here.top
        )
        stuck = last is not None and moved
    if not (back_again or stuck):
        return None
    return max(1, round((end - here.top) / here.height))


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
    # A control the verifier has just refused on this page is no way out.
    refused = {
        f"[{c.args.get('bid')}]"
        for s in history
        if s.result is None and s.observation.url == page.url
        for c in s.subskill.calls
    }
    ways = [
        m.group(1)
        for rx in (_SEARCH_BOX, _NEXT)
        if (m := rx.search(page.axtree_text)) and m.group(1).split(" ", 1)[0] not in refused
    ]
    if ways:
        note += ", for example " + " or ".join(ways)
    return note + ", or go to another page."
