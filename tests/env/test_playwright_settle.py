"""PlaywrightDriver waits for a page's late requests: needs the browser extra and Chromium.

Skipped where no browser can start (CI installs neither)."""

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
