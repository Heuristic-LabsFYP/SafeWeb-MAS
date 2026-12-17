"""PlaywrightDriver on small local pages: needs the browser extra and an installed Chromium.

Skipped where no browser can start (CI installs neither)."""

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
