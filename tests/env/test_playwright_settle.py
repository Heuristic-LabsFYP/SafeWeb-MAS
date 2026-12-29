"""PlaywrightDriver waits for a page's late requests: needs the browser extra and Chromium.

Skipped where no browser can start (CI installs neither)."""

import time

import pytest

pytest.importorskip("playwright.sync_api")

from safeweb_mas.env.browser import BrowserEnvOptions, PlaywrightDriver  # noqa: E402

SITE = "http://local.test"

# Like many applications, the page draws an empty list first and fetches its items a moment
# later, after a click.
PAGE = """<!DOCTYPE html><html><body>
<button bid="1" onclick="load()">Show issues</button>
<ul id="list"><li>There are no open issues</li></ul>
<script>
function load() {
  setTimeout(async () => {
    const items = await (await fetch('/api/issues')).json();
    document.getElementById('list').innerHTML = items.map(i => `<li>${i}</li>`).join('');
  }, 200);
}
</script>
</body></html>"""


def serve(route):
    if route.request.url.endswith("/api/issues"):
        route.fulfill(json=["404 on the home page", "Broken link"])
    else:
        route.fulfill(content_type="text/html", body=PAGE)


def driver_with(settle_ms):
    try:
        d = PlaywrightDriver(
            BrowserEnvOptions(base_url=SITE, action_timeout_ms=3000, settle_ms=settle_ms)
        )
    except Exception as exc:  # no browser installed here
        pytest.skip(f"no browser: {str(exc).splitlines()[0]}")
    d.new_session()
    d.page.context.route(f"{SITE}/**", serve)
    return d


def listed(d):
    return d.page.locator("#list").inner_text()


def test_a_click_waits_for_the_items_the_page_fetches_afterwards():
    d = driver_with(3000)
    try:
        d.goto(f"{SITE}/issues")
        d.click_bid("1")
        assert "404 on the home page" in listed(d)
    finally:
        d.close()


def test_without_settling_the_placeholder_is_what_is_seen():
    d = driver_with(0)
    try:
        d.goto(f"{SITE}/issues")
        d.click_bid("1")
        assert listed(d) == "There are no open issues"
    finally:
        d.close()


def test_scroll_position_reports_the_part_of_the_page_on_screen():
    d = driver_with(0)
    try:
        d.page.set_content("<body style='margin:0'><div style='height:3000px'>long</div></body>")
        top, height, total = d.scroll_position()
        assert (top, height) == (0, 720) and total >= 3000
        d.scroll("down")
        d.page.wait_for_timeout(200)
        assert d.scroll_position()[0] == 720
    finally:
        d.close()


# A page as busy as one that draws charts: it moves only some time after the wheel turned.
BUSY = """<body style='margin:0'><div style='height:3000px'>charts</div><script>
addEventListener('wheel', (e) => {
  e.preventDefault();
  setTimeout(() => scrollBy(0, e.deltaY), 700);
}, {passive: false});
</script></body>"""


def test_a_scroll_is_over_only_when_a_busy_page_has_moved():
    d = driver_with(0)
    try:
        d.page.set_content(BUSY)
        tops = []
        for direction in ("down", "down", "up"):
            d.scroll(direction)
            tops.append(d.scroll_position()[0])
        assert tops == [720, 1440, 720]
    finally:
        d.close()


MENU = """<body style='margin:0'><{tag} style='position:fixed;left:0;top:0;width:200px;
height:720px;overflow:auto'><a href='#' bid='1'>Contributors</a>
<div style='height:1100px'>menu</div></{tag}>
<main style='margin-left:200px;height:2600px'>charts</main></body>"""


@pytest.mark.parametrize(("tag", "tops"), [("aside", [720, 1440, 720]), ("section", [0, 720, 720])])
def test_with_the_pointer_on_a_side_menu_the_page_scrolls(tag, tops):
    d = driver_with(0)
    try:
        d.page.set_content(MENU.format(tag=tag))
        d.click_bid("1")
        seen = []
        for direction in ("down", "down", "up"):
            d.scroll(direction)
            seen.append(d.scroll_position()[0])
        assert seen == tops  # any other box, such as a dialog's list, still scrolls by itself
    finally:
        d.close()


def test_scrolling_on_at_the_end_of_a_page_does_not_wait():
    d = driver_with(0)
    try:
        d.page.set_content("<body style='margin:0'><div style='height:300px'>short</div></body>")
        started = time.monotonic()
        d.scroll("down")
        d.scroll("up")
        assert time.monotonic() - started < 2
    finally:
        d.close()


def test_a_crashed_tab_is_replaced_at_the_same_address():
    d = driver_with(3000)
    try:
        d.goto(f"{SITE}/issues")
        d.page.close()  # a closed tab stands in for a crashed one
        assert d.crashed()
        assert d.recover() == f"{SITE}/issues"
        assert not d.crashed() and d.url() == f"{SITE}/issues"
        d.click_bid("1")
        assert "Broken link" in listed(d)
    finally:
        d.close()
