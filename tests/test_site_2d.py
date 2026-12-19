"""Browser checks for the 2D page and the navigation bar in the built site (dist/)."""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_jack_3d_interface import free_port  # noqa: E402


@pytest.fixture(scope="module")
def site():
    if not (ROOT / "dist" / "2d" / "index.html").exists():
        pytest.skip("dist/ has not been built")
    port = str(free_port())
    server = subprocess.Popen([sys.executable, "-m", "http.server", port, "-d", "dist", "-b", "127.0.0.1"],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    address = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(address, timeout=2)
            break
        except OSError:
            time.sleep(0.5)
    yield address
    server.terminate()
    server.wait()


def test_2d_page(site):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        problems = []
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on("response", lambda r: r.status >= 400 and problems.append(f"{r.status} {r.url}"))
        page.goto(f"{site}/2d/")
        expect(page.get_by_role("heading", level=1)).to_contain_text("Jack in the Box (2D)")
        expect(page.locator(".katex").first).to_be_visible(timeout=30_000)
        assert page.locator(".katex-error").count() == 0
        page.wait_for_function("document.querySelector('video').readyState >= 1", timeout=30_000)
        assert page.evaluate("document.querySelector('video').duration") == pytest.approx(10, abs=0.5)
        for image in page.locator("main img").all():
            image.scroll_into_view_if_needed()
            image.evaluate("i => i.decode()")  # waits for a lazy image to load
            assert image.evaluate("i => i.naturalWidth > 0")
        # The code and the notebook live on GitHub only: none on the page, nothing to download
        assert page.locator("pre, details, a[download]").count() == 0
        assert not list((ROOT / "dist").rglob("*.ipynb"))
        expect(page.get_by_role("link", name="2D simulation")).to_have_attribute("aria-current", "page")
        page.get_by_role("link", name="3D simulation").click()
        page.wait_for_url(f"{site}/index.html")
        expect(page.get_by_role("link", name="3D simulation")).to_have_attribute("aria-current", "page")
        page.get_by_role("link", name="2D simulation").click()
        page.wait_for_url(f"{site}/2d/")
        assert problems == []
        browser.close()
