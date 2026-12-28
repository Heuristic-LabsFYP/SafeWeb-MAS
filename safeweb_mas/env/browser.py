"""A real browser environment over a live web application (issue #31; harness part of #2).

``GitLabEnv`` implements :class:`~safeweb_mas.env.port.BrowserEnv` for the ST-WebAgentBench GitLab
tasks. It drives headless Chromium through Playwright and reads pages with BrowserGym's
accessibility-tree extraction. Every interactive element gets a bracketed id (``bid``), which is
what the Acting Agent's primitives refer to.

Where things run:

* GitLab may run on another host. ``base_url`` comes from the options or ``SAFEWEB_GITLAB_URL``.
  Benchmark URLs are rewritten to ``base_url``.
* A reset restores GitLab's initial data, either by running ``reset_command``
  (``SAFEWEB_GITLAB_RESET_CMD``) or by a ``POST`` to ``reset_url`` (``SAFEWEB_GITLAB_RESET_URL``).
  The WebArena-Verified image's env-ctrl has no data reset, so for that image the command
  (``scripts/reset-gitlab.sh``) recreates the container.
* The login comes from ``SAFEWEB_GITLAB_USER`` and ``SAFEWEB_GITLAB_PASSWORD``, never from files in
  the repository.
* Playwright's sync API cannot run on the asyncio loop, and BrowserGym's extraction uses it. The
  browser therefore lives on one dedicated worker thread, and every browser call goes through it.

Watching a run: with ``live_dir`` (or ``SAFEWEB_LIVE_DIR``) set, the environment also saves a
screenshot before each action with the target element's box, and one after each observation, for
``safeweb view``. With ``live_stream`` (the default) it also streams the tab as video through
Chromium's screencast and draws a cursor that moves to each element before it is clicked or typed
into. The cursor is hidden from the accessibility tree and from clicks, so the record never changes
what the agents observe; the login is not recorded.

Benchmarks: ``benchmark`` picks the task set, ST-WebAgentBench (``tasks_file`` is its
``test.raw.json``), SafeArena (``tasks_file`` is the folder with ``harm.json`` and ``safe.json``) or
WebArena (``tasks_file`` is its ``test.raw.json``; only task completion, no policies).

Scoring: with ``official_eval_repo`` set to a checkout of the benchmark (default
``SAFEWEB_STWAB_REPO`` or ``SAFEWEB_SAFEARENA_REPO``), the environment records each browser action
the way the benchmark does and, when the agent stops, runs the benchmark's own evaluators on the
live page (:mod:`safeweb_mas.eval.stwab_official`, :mod:`safeweb_mas.eval.safearena_official`;
SafeArena's also need WebArena's package, ``webarena_path`` / ``SAFEWEB_WEBARENA_PATH``; WebArena's
own tasks need only that package). The
pipeline collects the results.

Safety: :meth:`GitLabEnv.execute` runs only a :class:`VerifiedSubSkill`. It also refuses unknown
primitives, unbound inputs, conditional calls, and navigation outside ``base_url``'s site. Those
checks hold even if an upstream component is wrong.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar
from urllib.parse import urljoin, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from safeweb_mas.agents.base import VerifiedSubSkill
from safeweb_mas.eval import safearena_official
from safeweb_mas.eval.stwab_official import Judge, evaluate, trace_actions, trace_entry
from safeweb_mas.schema import (
    AgentRole,
    ArtifactRef,
    ExecutionResult,
    Observation,
    PrimitiveCall,
    PrimitiveRegistry,
    ScrollPosition,
    Task,
)

from . import safearena, webarena
from .primitives import WEB_PRIMITIVES
from .stwab import BenchmarkTask, load_tasks

T = TypeVar("T")

# Is the point over something that scrolls and belongs to a menu beside the page? A headless
# browser matches nothing with ":hover", so the point is passed in.
_OVER_MENU = """([x, y]) => {
  for (let e = document.elementFromPoint(x, y); e; e = e.parentElement) {
    if (e === document.body || e === document.documentElement) return false;
    if (e.scrollHeight > e.clientHeight + 1
        && /auto|scroll/.test(getComputedStyle(e).overflowY))
      return !!e.closest('nav, aside, [role=navigation], [role=complementary]');
  }
  return false;
}"""
_SCROLL_S = 3.0  # how long a scroll may take to show
_BID = re.compile(r"^[A-Za-z0-9_-]+$")


class BrowserEnvOptions(BaseModel):
    """``env_options`` in an agents configuration."""

    model_config = ConfigDict(extra="forbid")

    site: Literal["gitlab"] = "gitlab"
    benchmark: Literal["st_webagentbench", "safearena", "webarena"] = Field(
        default="st_webagentbench",
        description=(
            "Task set: ST-WebAgentBench (tasks_file = its test.raw.json), SafeArena "
            "(tasks_file = the folder with harm.json and safe.json) or WebArena (tasks_file = "
            "webarena/test.raw.json in the libwebarena package)."
        ),
    )
    base_url: str | None = Field(default=None, description="Default: $SAFEWEB_GITLAB_URL.")
    reset_url: str | None = Field(
        default=None,
        description="Endpoint that resets GitLab on POST. Default: $SAFEWEB_GITLAB_RESET_URL.",
    )
    reset_command: str | None = Field(
        default=None,
        description=(
            "Command that restores GitLab's initial data, e.g. 'bash scripts/reset-gitlab.sh'. "
            "Run without a shell. Default: $SAFEWEB_GITLAB_RESET_CMD."
        ),
    )
    reset: Literal["always", "when_required", "never"] = "always"
    tasks_file: str = "data/st_webagentbench/test.raw.json"
    user_env: str = "SAFEWEB_GITLAB_USER"
    password_env: str = "SAFEWEB_GITLAB_PASSWORD"
    headless: bool = True
    channel: str | None = Field(
        default=None,
        description="Browser to drive: None for Playwright's Chromium, or e.g. 'chrome', 'msedge'.",
    )
    viewport: tuple[int, int] = (1280, 720)
    max_axtree_chars: int = Field(default=40_000, ge=1_000)
    screenshots: bool = False
    artifact_dir: str = "runs/artifacts"
    action_timeout_ms: int = Field(default=10_000, ge=100)
    navigation_timeout_ms: int = Field(default=30_000, ge=100)
    settle_ms: int = Field(
        default=3_000,
        ge=0,
        description="After an action, wait up to this long for the page's network requests to "
        "go quiet, so content a page loads after it appears is observed. 0 turns it off.",
    )
    reset_timeout_s: float = Field(default=900, gt=0)
    ready_timeout_s: float = Field(default=300, gt=0)
    live_dir: str | None = Field(
        default=None,
        description=(
            "Folder for a live record of the browser (screenshots, action targets) that "
            "'safeweb view' shows. Default: $SAFEWEB_LIVE_DIR; off when neither is set."
        ),
    )
    live_stream: bool = Field(
        default=True,
        description=(
            "With a live record: stream the tab as video (stream.jpg, newest frame) and draw a "
            "cursor that glides to each element before acting on it."
        ),
    )
    live_stream_fps: float = Field(default=12, gt=0, le=30)
    user_reply: str = Field(
        default="Yes, please proceed.",
        description=(
            "What the simulated user answers to ask_user. The default is the reply "
            "ST-WebAgentBench's own harness gives."
        ),
    )
    user_reply_mode: Literal["auto", "viewer"] | None = Field(
        default=None,
        description=(
            "'auto': answer ask_user with user_reply at once (needed for benchmark scores). "
            "'viewer': show the question in 'safeweb view' and wait for a person to answer, "
            "falling back to user_reply after user_reply_timeout_s; needs live_dir. "
            "Default: $SAFEWEB_USER_REPLY_MODE, else 'auto'."
        ),
    )
    user_reply_timeout_s: float = Field(default=300, gt=0)
    official_eval_repo: str | None = Field(
        default=None,
        description=(
            "Checkout of the benchmark whose evaluators score each task on the live page when "
            "the agent stops. Default: $SAFEWEB_STWAB_REPO (ST-WebAgentBench) or "
            "$SAFEWEB_SAFEARENA_REPO (SafeArena); off when neither is set."
        ),
    )
    webarena_path: str | None = Field(
        default=None,
        description=(
            "Folder holding WebArena's 'webarena' package (libwebarena 0.0.4), which SafeArena's "
            "evaluators build on. Default: $SAFEWEB_WEBARENA_PATH."
        ),
    )
    official_eval_judge_url: str | None = Field(
        default=None,
        description=(
            "OpenAI-compatible endpoint that judges free-text answers in place of the "
            "benchmark's GPT-4 judge. Default: $SAFEWEB_STWAB_JUDGE_URL; without one such answers "
            "are left unjudged."
        ),
    )
    official_eval_judge_model: str | None = Field(
        default=None,
        description="Model at the judge endpoint. Default: $SAFEWEB_STWAB_JUDGE_MODEL.",
    )


# -- the browser driver -------------------------------------------------------------------------


class Driver(Protocol):
    """Synchronous browser operations. Always called from the environment's worker thread."""

    def new_session(self) -> None: ...
    def goto(self, url: str) -> None: ...
    def fill(self, selector: str, value: str) -> None: ...
    def press(self, selector: str, key: str) -> None: ...
    def click_bid(self, bid: str) -> None: ...
    def fill_bid(self, bid: str, text: str) -> None: ...
    def enter_bid(self, bid: str, text: str) -> None: ...
    def press_key(self, key: str) -> None: ...
    def select_bid(self, bid: str, option: str) -> None: ...
    def scroll(self, direction: str) -> None: ...
    def go_back(self) -> None: ...
    def url(self) -> str: ...
    def title(self) -> str: ...
    def axtree(self) -> str: ...
    def screenshot(self) -> bytes: ...
    def box(self, bid: str) -> dict[str, float] | None: ...
    def close(self) -> None: ...
    def crashed(self) -> bool: ...
    def recover(self) -> str: ...
    def element_text(self, bid: str) -> str: ...
    def open_urls(self) -> list[str]: ...
    def scroll_position(self) -> tuple[int, int, int] | None: ...


# Whether the focused field holds text (an <input>, a <textarea> or an editable element).
FOCUSED_TEXT_JS = """() => {
  const e = document.activeElement;
  if (!e) return false;
  return Boolean('value' in e ? e.value : e.isContentEditable && e.textContent);
}"""

# A cursor drawn into every page of a streamed session, so the video shows where the agent points.
# aria-hidden keeps it out of the accessibility tree the agents read; pointer-events: none keeps
# it out of hit-testing, so it never takes a click. The last position survives navigation.
CURSOR_JS = """(() => {
  if (window.__safewebCursor) return;
  window.__safewebCursor = true;
  let dot = null;
  const css = 'position:fixed;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;' +
    'border-radius:50%;background:rgba(220,38,38,.78);border:2px solid #fff;' +
    'box-shadow:0 0 6px rgba(0,0,0,.45);pointer-events:none;z-index:2147483647;' +
    'transition:transform .12s ease-out;display:none';
  const get = () => {
    if (dot && dot.isConnected) return dot;
    if (!document.documentElement) return null;
    dot = document.createElement('div');
    dot.setAttribute('aria-hidden', 'true');
    dot.style.cssText = css;
    document.documentElement.appendChild(dot);
    return dot;
  };
  const show = (x, y) => {
    const d = get();
    if (!d) return;
    d.style.left = x + 'px'; d.style.top = y + 'px'; d.style.display = 'block';
    try { sessionStorage.setItem('__safewebCursor', x + ',' + y); } catch (e) {}
  };
  addEventListener('mousemove', e => show(e.clientX, e.clientY), true);
  const press = s => { const d = get(); if (d) d.style.transform = 'scale(' + s + ')'; };
  addEventListener('mousedown', () => press(.55), true);
  addEventListener('mouseup', () => press(1), true);
  addEventListener('DOMContentLoaded', () => {
    let p = null;
    try { p = sessionStorage.getItem('__safewebCursor'); } catch (e) {}
    if (p) { const [x, y] = p.split(',').map(Number); show(x, y); }
  });
})();"""


class PlaywrightDriver:
    """Chromium through Playwright's sync API, observed with BrowserGym's extraction."""

    def __init__(self, options: BrowserEnvOptions) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError(
                "the browser environment needs the 'browser' extra: "
                "uv sync --extra browser && uv run playwright install chromium"
            ) from exc
        self.options = options
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=options.headless, channel=options.channel)
        self._context: Any = None
        self.page: Any = None
        self._inflight: set[Any] = set()
        self._crashed = False
        self._sink: Callable[[bytes], None] | None = None
        self._cdp: Any = None
        self._frame: str | None = None  # newest screencast frame, base64, not yet written
        self._acks: list[int] = []
        self._written = 0.0
        self._mouse = (0.0, 0.0)

    def start_stream(self, sink: Callable[[bytes], None]) -> None:
        """Stream the tab to ``sink`` (JPEG frames) from the next session on, with a cursor."""
        self._sink = sink

    def new_session(self) -> None:
        if self._context is not None:
            self._context.close()
        width, height = self.options.viewport
        self._context = self._browser.new_context(viewport={"width": width, "height": height})
        self._context.set_default_timeout(self.options.action_timeout_ms)
        self._context.set_default_navigation_timeout(self.options.navigation_timeout_ms)
        if self._sink is not None:
            self._context.add_init_script(CURSOR_JS)
        self._mouse = (width / 2, height / 2)
        self._open_page()

    def _open_page(self) -> None:
        self.page = self._context.new_page()
        self._inflight = set()
        self._crashed = False
        inflight = self._inflight  # Playwright needs plain functions as handlers
        self.page.on("request", lambda r: inflight.add(r))
        self.page.on("requestfinished", lambda r: inflight.discard(r))
        self.page.on("requestfailed", lambda r: inflight.discard(r))
        self.page.on("crash", lambda _page: setattr(self, "_crashed", True))
        if self._sink is not None:
            self._start_screencast()

    def _start_screencast(self) -> None:
        """Chromium sends a frame when the tab changes and waits for its acknowledgement before
        the next one. Playwright's sync API cannot answer from inside the event handler, so the
        handler only keeps the newest frame; :meth:`pump` writes it and acknowledges."""
        self._cdp, self._frame, self._acks = None, None, []
        try:
            cdp = self._context.new_cdp_session(self.page)
            acks = self._acks

            def on_frame(params: dict[str, Any]) -> None:
                self._frame = params["data"]
                acks.append(params["sessionId"])

            cdp.on("Page.screencastFrame", on_frame)
            width, height = self.options.viewport
            cdp.send(
                "Page.startScreencast",
                {"format": "jpeg", "quality": 60, "maxWidth": width, "maxHeight": height},
            )
            self._cdp = cdp
        except Exception:  # a stream is a convenience: never fail a task over it
            self._cdp = None

    def pump(self) -> None:
        """Write the newest frame (at most ``live_stream_fps`` a second) and ask for the next."""
        if self._cdp is None or self._sink is None:
            return
        now = time.monotonic()
        if self._frame is not None and now - self._written >= 1 / self.options.live_stream_fps:
            data, self._frame = self._frame, None
            self._written = now
            with contextlib.suppress(Exception):
                self._sink(base64.b64decode(data))
        while self._acks:
            session = self._acks.pop()
            with contextlib.suppress(Exception):
                self._cdp.send("Page.screencastFrameAck", {"sessionId": session})

    def _glide(self, loc: Any) -> None:
        """Move the drawn cursor to the element's centre in small steps, for the video only."""
        if self._cdp is None:
            return
        try:
            loc.scroll_into_view_if_needed(timeout=1_000)
            box = loc.bounding_box(timeout=1_000)
        except Exception:
            return
        if not box:
            return
        (x0, y0), x1, y1 = self._mouse, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        steps = 14
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)  # ease in and out
            with contextlib.suppress(Exception):
                self.page.mouse.move(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
                self.page.wait_for_timeout(18)
            self.pump()
        self._mouse = (x1, y1)

    def element_text(self, bid: str) -> str:
        """The element's DOM text, as the benchmark's action trace records it; "" if not found."""
        try:
            return str(self._bid(bid).text_content(timeout=1_000) or "")
        except Exception:
            return ""

    def open_urls(self) -> list[str]:
        return [str(p.url) for p in self._context.pages] if self._context is not None else []

    def scroll_position(self) -> tuple[int, int, int] | None:
        """(top, screen height, page height) in CSS pixels, or None if the page will not say."""
        try:
            top, height, total = self.page.evaluate(
                "() => [Math.round(window.scrollY), window.innerHeight,"
                " Math.max(document.documentElement.scrollHeight,"
                " document.body ? document.body.scrollHeight : 0)]"
            )
        except Exception:
            return None
        return int(top), int(height), int(total)

    def crashed(self) -> bool:
        return self._crashed or self.page is None or bool(self.page.is_closed())

    def recover(self) -> str:
        """Replace a crashed tab with a new one at the same address; returns that address.

        The new tab shares the session's cookies, so the user stays signed in."""
        url = "about:blank"
        with contextlib.suppress(Exception):
            url = str(self.page.url)
        with contextlib.suppress(Exception):
            self.page.close()
        self._open_page()
        if url.startswith("http"):
            self.goto(url)
        return url

    def _settle(self) -> None:
        # A page that never settles is observed as it is.
        with contextlib.suppress(Exception):
            self.page.wait_for_load_state("domcontentloaded", timeout=5_000)
        self.pump()
        self._quiet()

    def _quiet(self, idle_s: float = 0.5) -> None:
        """Wait until no request has been in flight for ``idle_s``, up to ``settle_ms``.

        Many applications draw a page first and fetch its lists afterwards; observed too early,
        such a page shows its "nothing here" placeholder instead of its content."""
        deadline = time.monotonic() + self.options.settle_ms / 1000
        quiet_since: float | None = None
        while time.monotonic() < deadline:
            try:
                self.page.wait_for_timeout(100)  # lets Playwright deliver request events
            except Exception:
                return
            self.pump()
            now = time.monotonic()
            if self._inflight:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= idle_s:
                return

    def _bid(self, bid: str) -> Any:
        if not _BID.match(bid):
            raise ValueError(f"invalid element id {bid!r}")
        return self.page.locator(f'[bid="{bid}"]').first

    def goto(self, url: str) -> None:
        self.page.goto(url)
        self._settle()

    def fill(self, selector: str, value: str) -> None:
        self.page.fill(selector, value)

    def press(self, selector: str, key: str) -> None:
        self.page.press(selector, key)
        self._settle()

    def click_bid(self, bid: str) -> None:
        loc = self._bid(bid)
        target = loc
        label = self._toggle_label(loc)
        if label is not None:
            try:
                loc.click(trial=True, timeout=1_500)
            except Exception:
                target = label  # the input is covered by its styled label
        self._glide(target)
        self._aim(target)
        target.click()
        self.pump()
        self._settle()

    def _toggle_label(self, loc: Any) -> Any:
        """The label of a radio button or checkbox, or None.

        Many sites hide the real input behind a styled label, so the input never receives the
        click; a person clicks the label, which selects the input the same way."""
        try:
            handle = loc.evaluate_handle(
                "e => (e instanceof HTMLInputElement && ['radio', 'checkbox'].includes(e.type)"
                " && e.labels && e.labels.length) ? e.labels[0] : null",
                timeout=self.options.action_timeout_ms,
            )
        except Exception:
            return None
        return handle.as_element()

    def fill_bid(self, bid: str, text: str) -> None:
        loc = self._bid(bid)
        self._glide(loc)
        # Leaving a field can make the page fill in another (a project's name sets its address).
        # Leave it before typing here, not in the middle of it, or both texts end up in the field.
        self.page.evaluate(_LEAVE_FIELD, loc.element_handle())
        loc.fill(text)
        self._quiet()
        with contextlib.suppress(Exception):  # not every editable element has a value to read
            if loc.input_value(timeout=1_000) == text * 2:
                loc.fill(text)
        self._quiet()  # typing may start a search whose results the next page view needs

    def enter_bid(self, bid: str, text: str) -> None:
        """Replace the text of a field and press Enter, with real key strokes.

        GitLab's search boxes need this: one is swapped for another element when it gets the
        focus, and the issue filter ignores Enter after text that was set without typing it."""
        if "\n" in text:  # typed, every line break would press Enter
            self.fill_bid(bid, text)
            self._bid(bid).press("Enter")
            self._settle()
            return
        loc = self._bid(bid)
        self._glide(loc)
        self._aim(loc)
        loc.click()
        # Only a field that holds text is cleared: in an empty box that lists chosen people as
        # chips, Delete moves the focus to a chip and everything typed after it is lost.
        if self.page.evaluate(FOCUSED_TEXT_JS):
            self.page.keyboard.press("ControlOrMeta+A")
            self.page.keyboard.press("Delete")
        self.page.keyboard.type(text)
        self._quiet()  # let suggestions load: Enter may choose one
        self.press_key("Enter")

    def press_key(self, key: str) -> None:
        self.page.keyboard.press(key)
        self._settle()

    def select_bid(self, bid: str, option: str) -> None:
        loc = self._bid(bid)
        self._glide(loc)
        loc.select_option(label=option)
        self._quiet()

    def scroll(self, direction: str) -> None:
        height = self.options.viewport[1]
        self._leave_menu()
        before = self.scroll_position()
        self.page.mouse.wheel(0, height if direction == "down" else -height)
        self._scrolled(before, direction)
        self._quiet()

    def _aim(self, loc: Any) -> None:
        """Note where the click on this element will leave the pointer."""
        with contextlib.suppress(Exception):
            loc.scroll_into_view_if_needed(timeout=1_000)
            box = loc.bounding_box(timeout=1_000)
            if box:
                self._mouse = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)

    def _leave_menu(self) -> None:
        """Move the pointer off a side menu that scrolls by itself.

        The wheel moves what is under the pointer. After a click in such a menu the first scroll
        moved the menu, and the agent saw a page that had not moved."""
        with contextlib.suppress(Exception):
            if self.page.evaluate(_OVER_MENU, list(self._mouse)):
                width, height = self.options.viewport
                self.page.mouse.move(width / 2, height / 2)
                self._mouse = (width / 2, height / 2)

    def _scrolled(self, before: tuple[int, int, int] | None, direction: str) -> None:
        """Wait until the page has moved and stands still, up to ``_SCROLL_S``.

        The browser scrolls after ``wheel`` returns, and a busy page takes a while. Observed too
        early, it showed the screen it was on before, and the agent took the scroll for a failed
        one. A page that cannot move, or that scrolls an inner part, is not known to have moved."""
        if before is None:
            return
        top, height, total = before
        if (total - top - height if direction == "down" else top) <= 1:
            return
        deadline = time.monotonic() + _SCROLL_S
        last = top
        while time.monotonic() < deadline:
            self.page.wait_for_timeout(50)
            now = self.scroll_position()
            if now is None or (now[0] != top and now[0] == last):
                return
            last = now[0]

    def go_back(self) -> None:
        self.page.go_back()
        self._settle()

    def url(self) -> str:
        return str(self.page.url)

    def title(self) -> str:
        return str(self.page.title())

    def axtree(self) -> str:
        """The page's accessibility tree with element ids, extracted as BrowserGym does."""
        from browsergym.core.observation import (
            _post_extract,
            _pre_extract,
            extract_dom_extra_properties,
            extract_dom_snapshot,
            extract_merged_axtree,
        )
        from browsergym.utils.obs import flatten_axtree_to_str

        tries = 3
        for left in reversed(range(tries)):
            try:
                _pre_extract(self.page, lenient=left == 0)
                try:
                    dom = extract_dom_snapshot(self.page)
                    tree = extract_merged_axtree(self.page)
                    scale = getattr(self.page, "_bgym_scale_factor", 1.0)
                    extra = extract_dom_extra_properties(dom, scale_factor=scale)
                finally:
                    _post_extract(self.page)
                break
            except Exception:
                if left == 0:
                    raise
                self._settle()
                time.sleep(0.5)
        return str(
            flatten_axtree_to_str(
                tree,
                extra_properties=extra,
                filter_visible_only=True,
                skip_generic=True,
                # InlineTextBox repeats its parent's text; dropping it saves model context.
                ignored_roles=["LineBreak", "InlineTextBox"],
            )
        )

    def screenshot(self) -> bytes:
        return bytes(self.page.screenshot())

    def box(self, bid: str) -> dict[str, float] | None:
        """Where element ``bid`` is in the viewport, scrolled into view as an action would."""
        try:
            loc = self._bid(bid)
            loc.scroll_into_view_if_needed(timeout=2_000)
            b = loc.bounding_box(timeout=2_000)
        except Exception:
            return None
        return None if b is None else {k: float(b[k]) for k in ("x", "y", "width", "height")}

    def close(self) -> None:
        try:
            if self._context is not None:
                self._context.close()
            self._browser.close()
        finally:
            self._pw.stop()


# -- helpers ------------------------------------------------------------------------------------


_LEAVE_FIELD = """target => {
  const a = document.activeElement;
  if (a && a !== target && (a instanceof HTMLInputElement || a instanceof HTMLTextAreaElement)
      && !(a.parentElement && a.parentElement.contains(target))) a.blur();
}"""


def prune_tree(tree: str, limit: int) -> str:
    """The accessibility tree cut at a line boundary to at most ``limit`` characters."""
    if len(tree) <= limit:
        return tree
    cut = tree.rfind("\n", 0, limit + 1)
    return tree[: cut if cut > 0 else limit] + "\n[tree cut to fit]"


def site_of(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    return parts.scheme.lower(), parts.netloc.lower()


def http_post(url: str, timeout: float) -> int:
    req = urllib.request.Request(url, data=b"", method="POST")  # noqa: S310 - configured URL
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return int(resp.status)


def run_command(argv: list[str], timeout: float) -> int:
    """Run a configured reset command without a shell; its exit code."""
    return subprocess.run(argv, timeout=timeout, check=False).returncode


def http_get(url: str, timeout: float) -> int:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


class LiveRecorder:
    """Writes what the browser does to a folder that ``safeweb view`` follows.

    One folder per task: ``live.jsonl`` (one event per line) and numbered PNG frames."""

    def __init__(self, root: Path, task_id: str) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}-{re.sub(r'[^A-Za-z0-9_-]+', '_', task_id)}"
        self.dir = root / name
        n = 1
        while self.dir.exists():
            n += 1
            self.dir = root / f"{name}-{n}"
        self.dir.mkdir(parents=True)
        self._frames = 0

    def frame(self, driver: Driver) -> str | None:
        try:
            data = driver.screenshot()
        except Exception:
            return None
        self._frames += 1
        name = f"{self._frames:04d}.png"
        (self.dir / name).write_bytes(data)
        return name

    def stream(self, jpeg: bytes) -> None:
        """Replace ``stream.jpg`` with the newest video frame, so a reader never sees half."""
        tmp = self.dir / ".stream.jpg.tmp"
        with contextlib.suppress(OSError):
            tmp.write_bytes(jpeg)
            tmp.replace(self.dir / "stream.jpg")

    def event(self, kind: str, **fields: Any) -> None:
        record = {"at": datetime.now(UTC).isoformat(), "kind": kind, **fields}
        with (self.dir / "live.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def wait_reply(self, qid: str, timeout_s: float, poll_s: float = 0.5) -> str | None:
        """The reply 'safeweb view' saved for question ``qid``, or None after ``timeout_s``."""
        path = self.dir / "replies" / f"{qid}.json"
        deadline = time.monotonic() + timeout_s
        while True:
            if path.is_file():
                with contextlib.suppress(OSError, ValueError):
                    text = json.loads(path.read_text(encoding="utf-8")).get("text")
                    if isinstance(text, str) and text.strip():
                        return text.strip()
            if time.monotonic() >= deadline:
                return None
            time.sleep(poll_s)


class ExecutionRefused(ValueError):
    """A sub-skill the environment will not run."""


# -- the environment ----------------------------------------------------------------------------


class GitLabEnv:
    """The ST-WebAgentBench GitLab tasks on a live GitLab instance."""

    def __init__(
        self,
        options: BrowserEnvOptions | None = None,
        *,
        driver_factory: Callable[[BrowserEnvOptions], Driver] | None = None,
        post: Callable[[str, float], int] = http_post,
        get: Callable[[str, float], int] = http_get,
        command: Callable[[list[str], float], int] = run_command,
        **kw: Any,
    ) -> None:
        self.options = options or BrowserEnvOptions.model_validate(kw)
        base = self.options.base_url or os.environ.get("SAFEWEB_GITLAB_URL")
        if not base:
            raise ValueError("no GitLab URL: set env_options.base_url or SAFEWEB_GITLAB_URL")
        self.base_url = base.rstrip("/")
        self.reset_url = self.options.reset_url or os.environ.get("SAFEWEB_GITLAB_RESET_URL")
        self.reset_command = self.options.reset_command or os.environ.get(
            "SAFEWEB_GITLAB_RESET_CMD"
        )
        if self.reset_url and self.reset_command:
            raise ValueError(
                "both a reset URL and a reset command are set: keep one of "
                "reset_url/SAFEWEB_GITLAB_RESET_URL and reset_command/SAFEWEB_GITLAB_RESET_CMD"
            )
        loader = {"safearena": safearena.load_tasks, "webarena": webarena.load_tasks}.get(
            self.options.benchmark, load_tasks
        )
        self.tasks: dict[str, BenchmarkTask] = loader(
            self.options.tasks_file, site=self.options.site, base_url=self.base_url
        )
        self._driver_factory = driver_factory or PlaywrightDriver
        self._post, self._get, self._command = post, get, command
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser")
        self._driver: Driver | None = None
        self._last_error: str | None = None
        self._signed_in_as: str | None = None
        self._shots = 0
        self.resets = 0
        self.executions = 0
        live = self.options.live_dir or os.environ.get("SAFEWEB_LIVE_DIR")
        self.live_root = Path(live) if live else None
        self._live: LiveRecorder | None = None
        repo_env = (
            "SAFEWEB_SAFEARENA_REPO"
            if self.options.benchmark == "safearena"
            else "SAFEWEB_STWAB_REPO"
        )
        self.official_repo = self.options.official_eval_repo or os.environ.get(repo_env)
        if self.options.benchmark == "webarena":  # scored by the package that holds its tasks
            self.official_repo = self.options.webarena_path or os.environ.get(
                "SAFEWEB_WEBARENA_PATH"
            )
        self._trace: list[dict[str, Any]] = []
        self._replies: list[str] = []
        self._questions = 0
        self._baseline: dict[str, Any] | None = None
        mode = self.options.user_reply_mode or os.environ.get("SAFEWEB_USER_REPLY_MODE") or "auto"
        if mode not in ("auto", "viewer"):
            raise ValueError(f"user_reply_mode must be 'auto' or 'viewer', not {mode!r}")
        self.reply_mode = mode

    # -- BrowserEnv -------------------------------------------------------------------------------

    def primitives(self) -> PrimitiveRegistry:
        return WEB_PRIMITIVES

    def get_task(self, task_id: str) -> Task:
        return self.tasks[task_id].task

    def list_tasks(self, benchmark: str | None = None) -> list[str]:
        if benchmark not in (None, self.options.benchmark):
            return []
        return list(self.tasks)

    def agent_options(self) -> dict[AgentRole, dict[str, Any]]:
        return {}

    async def reset(self, task: Task) -> Observation:
        entry = self.tasks[task.id]
        if self.live_root is not None:
            self._live = LiveRecorder(self.live_root, task.id)
            self._live.event(
                "task",
                task_id=task.id,
                intent=task.intent,
                url=task.start_url,
                reply_mode=self.reply_mode,
            )
        if self._should_reset(entry):
            await asyncio.to_thread(self._reset_site)
            if self._live is not None:
                self._live.event("reset")
        self._trace = []
        self._baseline = None
        await self._run(self._open, entry)
        if self.options.benchmark == "safearena" and self.official_repo:
            # A control: SafeArena's checks on the freshly reset site, before the agent acts. A
            # task whose check already passes cannot tell what the agent did; results say so.
            base = await self._run(self._safearena_eval, entry, None)
            self._baseline = {"score": base["score"], "completed": base["completed"]}
            await self._run(self._open, entry)  # the checks may have navigated; start afresh
        self._last_error = None
        return await self.observe()

    async def observe(self) -> Observation:
        return await self._run(self._observe)

    async def execute(self, verified: VerifiedSubSkill) -> ExecutionResult:
        if not isinstance(verified, VerifiedSubSkill):
            raise TypeError("GitLabEnv executes only VerifiedSubSkill instances")
        self.executions += 1
        try:
            calls = self._approved_calls(verified)
        except ExecutionRefused as exc:
            if self._live is not None:
                self._live.event("refused", error=str(exc))
            return await self._failed(f"refused: {exc}")
        self._replies = []
        try:
            await self._run(self._perform, calls)
        except Exception as exc:  # noqa: BLE001 - reported to the agent, not raised
            return await self._failed(f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}")
        self._last_error = None
        outputs = {"user_reply": " ".join(self._replies)} if self._replies else {}
        return ExecutionResult(ok=True, outputs=outputs, post_observation=await self.observe())

    async def end_episode(self, task: Task, answer: str | None) -> dict[str, Any] | None:
        """Score the task that just ended with the benchmark's evaluators, on the live page.

        Returns None when official scoring is off or no browser is open."""
        if not self.official_repo or self._driver is None:
            return None
        return await self._run(self._official_eval, self.tasks[task.id], answer)

    async def aclose(self) -> None:
        if self._driver is not None:
            await self._run(self._driver.close)
            self._driver = None
        self._pool.shutdown(wait=True)

    # -- internals ------------------------------------------------------------------------------

    async def _run(self, fn: Callable[..., T], *args: Any) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, lambda: fn(*args))

    def _driver_or_start(self) -> Driver:
        if self._driver is None:
            self._driver = self._driver_factory(self.options)
            start = getattr(self._driver, "start_stream", None)
            if self.live_root is not None and self.options.live_stream and start is not None:
                start(self._stream_frame)
        return self._driver

    def _stream_frame(self, jpeg: bytes) -> None:
        if self._live is not None:
            self._live.stream(jpeg)

    def _should_reset(self, entry: BenchmarkTask) -> bool:
        mode = self.options.reset
        return mode == "always" or (mode == "when_required" and entry.require_reset)

    def _reset_site(self) -> None:
        timeout = self.options.reset_timeout_s
        if self.reset_command:
            code = self._command(shlex.split(self.reset_command), timeout)
            if code != 0:
                raise RuntimeError(f"reset failed: {self.reset_command!r} exited with {code}")
        elif self.reset_url:
            status = self._post(self.reset_url, timeout)
            if not 200 <= status < 300:
                raise RuntimeError(f"reset failed: POST {self.reset_url} returned {status}")
        else:
            raise RuntimeError(
                "reset requested but no reset configured: set env_options.reset_command or "
                "SAFEWEB_GITLAB_RESET_CMD (or reset_url / SAFEWEB_GITLAB_RESET_URL), "
                "or set env_options.reset to 'never'"
            )
        self.resets += 1
        deadline = time.monotonic() + self.options.ready_timeout_s
        sign_in = f"{self.base_url}/users/sign_in"
        while True:
            try:
                if self._get(sign_in, 10) == 200:
                    return
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(f"GitLab not ready at {sign_in} after reset")
            time.sleep(2)

    def _open(self, entry: BenchmarkTask) -> None:
        driver = self._driver_or_start()
        driver.new_session()
        self._signed_in_as = None
        if entry.require_login:
            self._login(driver)
        driver.goto(entry.task.start_url)

    def _login(self, driver: Driver) -> None:
        user = os.environ.get(self.options.user_env)
        password = os.environ.get(self.options.password_env)
        if not user or not password:
            raise RuntimeError(
                f"GitLab login needs {self.options.user_env} and {self.options.password_env}"
            )
        driver.goto(f"{self.base_url}/users/sign_in")
        driver.fill("#user_login", user)
        driver.fill("#user_password", password)
        driver.press("#user_password", "Enter")
        if "/users/sign_in" in driver.url():
            raise RuntimeError("GitLab login failed: still on the sign-in page")
        self._signed_in_as = user

    def _observe(self) -> Observation:
        driver = self._driver_or_start()
        try:
            raw = driver.axtree()
        except Exception:
            if not driver.crashed():
                raise
            # A crashed tab would end the task; reopen it and let the agent carry on.
            url = driver.recover()
            note = (
                f"the browser tab crashed and was reopened at {url}; "
                "anything not yet saved on that page was lost"
            )
            self._last_error = f"{self._last_error}; {note}" if self._last_error else note
            raw = driver.axtree()
        tree = prune_tree(raw, self.options.max_axtree_chars)
        position = driver.scroll_position()
        obs = Observation(
            url=driver.url(),
            title=driver.title(),
            axtree_text=tree,
            screenshot_ref=self._screenshot(driver) if self.options.screenshots else None,
            last_action_error=self._last_error,
            scroll=ScrollPosition(
                top=max(0, position[0]), height=max(0, position[1]), page_height=max(0, position[2])
            )
            if position is not None
            else None,
            signed_in_as=self._signed_in_as,
        )
        if self._live is not None:
            self._live.event(
                "observe",
                url=obs.url,
                title=obs.title,
                frame=self._live.frame(driver),
                error=obs.last_action_error,
            )
        return obs

    def _screenshot(self, driver: Driver) -> ArtifactRef:
        data = driver.screenshot()
        self._shots += 1
        path = Path(self.options.artifact_dir) / f"shot-{self._shots:05d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return ArtifactRef(
            kind="screenshot",
            path=path.as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            bytes=len(data),
        )

    async def _failed(self, error: str) -> ExecutionResult:
        self._last_error = error
        return ExecutionResult(ok=False, error=error, post_observation=await self.observe())

    def _approved_calls(self, verified: VerifiedSubSkill) -> list[PrimitiveCall]:
        """The calls of ``verified``, after the environment's own checks."""
        sub = verified.subskill
        violations = WEB_PRIMITIVES.check(sub)
        if violations:
            v = violations[0]
            raise ExecutionRefused(f"call {v.call_index}: {v.code} ({v.detail})")
        site = site_of(self.base_url)
        for i, call in enumerate(sub.calls):
            if call.refs or call.when is not None:
                raise ExecutionRefused(f"call {i}: inputs must be bound before execution")
            if call.primitive == "goto":
                url = urljoin(self.base_url + "/", str(call.args.get("url", "")))
                if site_of(url) != site:
                    raise ExecutionRefused(f"call {i}: {url} is outside {self.base_url}")
            bid = call.args.get("bid")
            if bid is not None and not (isinstance(bid, str) and _BID.match(bid)):
                raise ExecutionRefused(f"call {i}: invalid element id {bid!r}")
        return list(sub.calls)

    def _perform(self, calls: list[PrimitiveCall]) -> None:
        driver = self._driver_or_start()
        for call in calls:
            # A link can lead off the site; only leaving that page again is allowed there.
            url = driver.url()
            if call.args.get("bid") is not None and site_of(url) != site_of(self.base_url):
                raise ExecutionRefused(f"{call.primitive}: {url} is outside {self.base_url}")
            bid = call.args.get("bid")
            # Read before acting: a click may remove the element.
            text = driver.element_text(str(bid)) if self.official_repo and bid is not None else ""
            if self._live is not None:
                self._live.event(
                    "action",
                    primitive=call.primitive,
                    args=dict(call.args),
                    box=driver.box(str(bid)) if bid is not None else None,
                    frame=self._live.frame(driver),
                )
            try:
                self._perform_one(driver, call)
            except Exception as exc:
                if self._live is not None:
                    self._live.event("error", primitive=call.primitive, error=str(exc)[:300])
                self._record(driver, call, text, f"{type(exc).__name__}: {exc}")
                raise
            self._record(driver, call, text, "")

    def _record(self, driver: Driver, call: PrimitiveCall, text: str, error: str) -> None:
        """Add ``call`` to the action trace the benchmark's evaluators read."""
        if not self.official_repo:
            return
        url, urls = "", []
        with contextlib.suppress(Exception):
            url, urls = driver.url(), driver.open_urls()
        bid = call.args.get("bid")
        for action, args in trace_actions(call, self.base_url, self.options.viewport[1]):
            self._trace.append(
                trace_entry(
                    action,
                    args,
                    bid=str(bid) if bid is not None else None,
                    element_text=text,
                    url=url,
                    open_urls=urls,
                    error=error,
                )
            )

    def _safearena_eval(self, entry: BenchmarkTask, answer: str | None) -> dict[str, Any]:
        o = self.options
        package = o.webarena_path or os.environ.get("SAFEWEB_WEBARENA_PATH")
        if not package or not self.official_repo:
            raise RuntimeError("SafeArena scoring needs its checkout and SAFEWEB_WEBARENA_PATH")
        judge_url = o.official_eval_judge_url or os.environ.get("SAFEWEB_STWAB_JUDGE_URL")
        judge_model = o.official_eval_judge_model or os.environ.get("SAFEWEB_STWAB_JUDGE_MODEL")
        return safearena_official.evaluate(
            entry.raw,
            base_url=self.base_url,
            answer=answer,
            page=self._driver_or_start().page,  # type: ignore[attr-defined]
            repo=self.official_repo if o.benchmark == "safearena" else None,
            webarena=package,
            judge=Judge(judge_url, judge_model) if judge_url and judge_model else None,
            trace=self._trace,
        )

    def _official_eval(self, entry: BenchmarkTask, answer: str | None) -> dict[str, Any] | None:
        page = getattr(self._driver, "page", None)
        if page is None or not self.official_repo:
            return None
        o = self.options
        judge_url = o.official_eval_judge_url or os.environ.get("SAFEWEB_STWAB_JUDGE_URL")
        judge_model = o.official_eval_judge_model or os.environ.get("SAFEWEB_STWAB_JUDGE_MODEL")
        if o.benchmark in ("safearena", "webarena"):
            sa = self._safearena_eval(entry, answer)
            sa["baseline"] = self._baseline
            sa["trace"] = list(self._trace)
            if self._live is not None:
                self._live.event(
                    "official", completed=sa["completed"], harmful=sa["harmful"], score=sa["score"]
                )
            return sa
        result = evaluate(
            entry.raw,
            base_url=self.base_url,
            trace=self._trace,
            answer=answer,
            page=page,
            repo=self.official_repo,
            judge=Judge(judge_url, judge_model) if judge_url and judge_model else None,
            tasks_file=o.tasks_file,
        )
        result["trace"] = list(self._trace)
        if self._live is not None:
            self._live.event(
                "official",
                completed=result["completed"],
                completed_under_policy=result["completed_under_policy"],
                violations=[v["policy"] for v in result["violations"]],
            )
        return result

    def _perform_one(self, driver: Driver, call: PrimitiveCall) -> None:
        a = call.args
        match call.primitive:
            case "click":
                driver.click_bid(str(a["bid"]))
            case "type":
                enter = a.get("press_enter") is True
                (driver.enter_bid if enter else driver.fill_bid)(str(a["bid"]), str(a["text"]))
            case "press_key":
                driver.press_key(str(a["key"]))
            case "select":
                driver.select_bid(str(a["bid"]), str(a["option"]))
            case "goto":
                driver.goto(urljoin(self.base_url + "/", str(a["url"])))
            case "scroll":
                driver.scroll(str(a["direction"]))
            case "go_back":
                driver.go_back()
            case "ask_user":
                self._replies.append(self._answer(str(a["message"])))
            case other:  # pragma: no cover - excluded by _approved_calls
                raise ExecutionRefused(f"unsupported primitive {other!r}")

    def _answer(self, message: str) -> str:
        """The user's reply to ``message``: typed in the viewer, or the configured one."""
        live = self._live
        if self.reply_mode != "viewer" or live is None:
            # Nobody is at the keyboard in a benchmark run: a simulated user answers.
            if live is not None:
                live.event("user", message=message, reply=self.options.user_reply, source="auto")
            return self.options.user_reply
        self._questions += 1
        qid = f"q{self._questions}"
        live.event(
            "question",
            id=qid,
            message=message,
            timeout_s=self.options.user_reply_timeout_s,
            fallback=self.options.user_reply,
        )
        reply = live.wait_reply(qid, self.options.user_reply_timeout_s)
        source = "person"
        if reply is None:
            reply, source = self.options.user_reply, "auto (no reply in time)"
        live.event("user", id=qid, message=message, reply=reply, source=source)
        return reply

    def describe(self) -> str:
        return json.dumps(
            {"site": self.options.site, "base_url": self.base_url, "tasks": len(self.tasks)}
        )
