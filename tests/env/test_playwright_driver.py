"""PlaywrightDriver on small local pages: needs the browser extra and an installed Chromium.

Skipped where no browser can start (CI installs neither)."""

import base64

import pytest

pytest.importorskip("playwright.sync_api")

from safeweb_mas.env.browser import BrowserEnvOptions, PlaywrightDriver  # noqa: E402

# A radio button hidden behind its styled label, as many sites (GitLab among them) do it, next to
# a plain radio button, a checkbox and a button.
PAGE = """<!DOCTYPE html><html><body>
<style>
  .styled { position: relative; display: inline-block; padding-left: 28px; }
  .styled input { position: absolute; left: 4px; top: 2px; }
  .styled label::before { content: ""; position: absolute; left: 0; top: 0; width: 24px;
                          height: 24px; background: #ccc; z-index: 2; }
</style>
<div class="styled"><input type="radio" id="priv" name="vis" value="0" bid="10">
  <label for="priv">Private</label></div>
<div class="styled"><input type="radio" id="pub" name="vis" value="20" bid="11">
  <label for="pub">Public</label></div>
<input type="radio" id="plain" name="other" bid="12"><label for="plain">Plain</label>
<input type="checkbox" id="agree" bid="13"><label for="agree">Agree</label>
<button bid="14" onclick="this.textContent='clicked'">Go</button>
</body></html>"""


@pytest.fixture(scope="module")
def driver():
    try:
        d = PlaywrightDriver(
            BrowserEnvOptions(base_url="http://local.test", action_timeout_ms=3000)
        )
    except Exception as exc:  # no browser installed here
        pytest.skip(f"no browser: {str(exc).splitlines()[0]}")
    d.new_session()
    yield d
    d.close()


def checked(driver, bid):
    return driver.page.locator(f'[bid="{bid}"]').is_checked()


def test_click_reaches_toggles_covered_by_their_label_and_plain_elements(driver):
    driver.page.set_content(PAGE)
    driver.click_bid("10")
    assert checked(driver, "10")
    driver.click_bid("11")
    assert checked(driver, "11") and not checked(driver, "10")
    driver.click_bid("12")
    assert checked(driver, "12")
    driver.click_bid("13")
    assert checked(driver, "13")
    driver.click_bid("13")
    assert not checked(driver, "13")  # a second click unchecks, as with the input itself
    driver.click_bid("14")
    assert driver.page.locator('[bid="14"]').text_content() == "clicked"


def test_a_streamed_session_shows_a_cursor_the_agents_never_see(driver):
    frames: list[bytes] = []
    driver.start_stream(frames.append)
    try:
        driver.new_session()
        # A real navigation, as on a site: the cursor script runs on every new document.
        driver.page.goto("data:text/html;base64," + base64.b64encode(PAGE.encode()).decode())
        before = driver.axtree()
        driver.click_bid("14")  # glides there, then clicks
        assert driver.page.locator('[bid="14"]').text_content() == "clicked"
        assert frames and all(f.startswith(b"\xff\xd8") for f in frames)  # JPEG frames
        cursor = driver.page.locator("div[aria-hidden=true]")
        assert cursor.count() == 1
        assert cursor.evaluate("e => getComputedStyle(e).pointerEvents") == "none"
        # What the agents read gains nothing but the clicked button's new state: no cursor.
        added = set(driver.axtree().splitlines()) - set(before.splitlines())
        assert added == {"\t[14] button 'clicked', focused"}
    finally:
        driver._sink = None  # back to a plain session for the other tests
        driver.new_session()


def test_a_field_filled_in_by_the_page_is_not_doubled(driver):
    # As on GitLab's new-project form: leaving the name fills in the address.
    driver.page.set_content(
        '<input bid="1" onchange="slug.value = this.value"><input bid="2" id="slug">'
    )
    driver.fill_bid("1", "autoagi")
    driver.fill_bid("2", "autoagi")
    assert driver.page.locator('[bid="2"]').input_value() == "autoagi"


def test_enter_reaches_a_search_box_that_is_swapped_when_focused(driver):
    # As GitLab's top search: focusing the box replaces it, so its element id is gone.
    driver.page.set_content("""<form onsubmit="document.title = 'found ' + q.value; return false">
      <input bid="1" onfocus="const n = document.createElement('input'); n.id = 'q';
        this.replaceWith(n); n.focus()"></form>""")
    driver.enter_bid("1", "ffmpeg")
    assert driver.title() == "found ffmpeg"


def test_enter_works_where_only_typed_text_counts_and_replaces_old_text(driver):
    # As GitLab's issue filter: it follows the key strokes, not the value set on the element.
    driver.page.set_content("""<input bid="1" value="old" onkeydown="
      if (event.key === 'Enter') document.title = this.value + '/' + (this.typed || '');
      else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey)
        this.typed = (this.typed || '') + event.key">""")
    driver.enter_bid("1", "404")
    assert driver.title() == "404/404"


def test_several_names_can_be_entered_into_a_box_that_keeps_them_as_chips(driver):
    # As GitLab's invite box: in an empty field, Delete moves the focus to the last chip.
    driver.page.set_content("""<span id="chips" tabindex="0"></span><input bid="1" onkeydown="
      const chips = document.getElementById('chips');
      if (event.key === 'Enter' && this.value) { chips.append(this.value + ','); this.value = ''; }
      else if (event.key === 'Delete' && !this.value && chips.textContent) chips.focus();">""")
    for name in ("ann", "bob", "cem"):
        driver.enter_bid("1", name)
    assert driver.page.locator("#chips").text_content() == "ann,bob,cem,"
