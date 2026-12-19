"""Browser checks for jack_3d.py, on the local app and on the exported static page.

The exported page is tested when dist/ exists. Build it first with:
    .venv/bin/python build_site.py
"""
import base64
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
GREEN, GREY, BLUE = "rgb(21, 128, 61)", "rgb(75, 85, 99)", "rgb(56, 189, 248)"
WHITE, DARK = "rgb(255, 255, 255)", "rgb(11, 18, 32)"
LOCK_LINE = "Locked while the simulation is active. Press Restart to change values."
LOAD = 240_000  # ms; the exported page downloads Python first


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module", params=["local", "exported"])
def url(request):
    port = str(free_port())
    if request.param == "local":
        command = [sys.executable, "-m", "marimo", "run", "jack_3d.py", "--headless",
                   "--no-token", "--port", port]
    else:
        if not (ROOT / "dist" / "index.html").exists():
            pytest.skip("dist/ has not been built")
        command = [sys.executable, "-m", "http.server", port, "-d", "dist", "-b", "127.0.0.1"]
    server = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    address = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(address, timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("the server did not start")
        yield address
    finally:
        server.terminate()
        server.wait()


@pytest.fixture(scope="module")
def page(url):
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1300, "height": 900})
        page.problems = []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        page.goto(url)
        expect(page.locator(".jack-view .main")).to_have_text("Play", timeout=LOAD)
        expect(page.get_by_text("Conservation checks and plots appear here")).to_be_visible(timeout=LOAD)
        expect(page.locator(".jack-view canvas")).to_be_visible(timeout=60_000)
        yield page
        browser.close()


def check_state(page, label, background, text, locked, timeout=40_000):
    main = page.locator(".jack-view .main")
    expect(main).to_have_text(label, timeout=timeout)
    page.mouse.move(1, 1)  # leave any hover color
    expect(main).to_have_css("background-color", background)
    expect(main).to_have_css("color", text)
    expect(main).to_have_css("opacity", "1")
    expect(main).to_have_css("cursor", "pointer")
    panel = page.get_by_test_id("sliders")
    expect(panel).to_have_attribute("data-locked", str(locked).lower(), timeout=30_000)
    expect(panel).to_have_css("opacity", "0.45" if locked else "1")
    if locked:
        expect(panel).to_have_css("cursor", "not-allowed")
    expect(page.get_by_text(LOCK_LINE)).to_have_count(1 if locked else 0)
    assert page.locator("[role=slider]").count() == 7
    assert page.locator("[role=slider][data-disabled]").count() == (7 if locked else 0)


ready = dict(label="Play", background=GREEN, text=WHITE, locked=False)
running = dict(label="Pause", background=GREY, text=WHITE, locked=True)
paused = dict(label="Play", background=GREEN, text=WHITE, locked=True)
finished = dict(label="Restart", background=BLUE, text=DARK, locked=True)


def values(page):
    return [s.get_attribute("aria-valuenow") for s in page.locator("[role=slider]").all()]


def try_to_move(page, index):
    """Try the mouse, then the keyboard."""
    slider = page.locator("[role=slider]").nth(index)
    spot = slider.bounding_box()
    x, y = spot["x"] + spot["width"] / 2, spot["y"] + spot["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 60, y, steps=5)
    page.mouse.up()
    slider.evaluate("e => e.focus()")
    page.keyboard.press("ArrowRight")


def clock(page):
    return float(re.match(r"[\d.]+", page.locator(".clock").inner_text()).group())


def test_full_cycle(page):
    main, restart = page.locator(".jack-view .main"), page.locator(".jack-view .restart")
    check_state(page, **ready)

    # Sliders move in Ready, with the mouse and with the keyboard
    before = values(page)
    try_to_move(page, 2)
    page.wait_for_timeout(1500)
    chosen = values(page)
    assert chosen[2] != before[2] and chosen[:2] == before[:2]
    check_state(page, **ready)

    main.click()
    check_state(page, **running)
    expect(restart).to_be_hidden()
    # Only two sliders here, so the 10 s run is still going when it is resumed below.
    # All seven are tried while paused, where the lock is the same.
    for k in (0, 6):
        try_to_move(page, k)
    assert values(page) == chosen

    main.click()
    check_state(page, **paused)
    expect(restart).to_be_visible()
    expect(restart).to_have_css("background-color", BLUE)
    for k in range(7):
        try_to_move(page, k)
    assert values(page) == chosen
    frozen = clock(page)
    page.wait_for_timeout(700)
    assert clock(page) == frozen

    main.click()
    check_state(page, **running)
    assert clock(page) >= frozen
    expect(page.get_by_role("heading", name="Conservation checks")).to_be_visible(timeout=60_000)
    assert page.get_by_text("✓ Conserved").count() == 3
    assert page.get_by_text("✗").count() == 0

    check_state(page, **finished)
    assert clock(page) == 10
    try_to_move(page, 0)
    assert values(page) == chosen

    main.click()
    check_state(page, **ready)
    assert values(page) == chosen  # the user's last values are kept
    assert clock(page) == 0


def test_restart_from_paused(page):
    main = page.locator(".jack-view .main")
    check_state(page, **ready)
    main.click()
    check_state(page, **running)
    main.click()
    check_state(page, **paused)
    page.locator(".jack-view .restart").click()
    check_state(page, **ready)


def test_reset_to_defaults_only_in_ready(page):
    reset = page.get_by_role("button", name="Reset to defaults")
    main = page.locator(".jack-view .main")
    main.click()
    check_state(page, **running)
    expect(reset).to_be_disabled()
    main.click()
    page.locator(".jack-view .restart").click()
    check_state(page, **ready)
    reset.click()
    expect(page.locator("[role=slider]").nth(2)).to_have_attribute("aria-valuenow", "8", timeout=30_000)


def test_keyboard_focus_ring(page):
    page.locator(".jack-view .main").focus()
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Tab")
    expect(page.locator(".jack-view .main")).to_have_css("outline-style", "solid")


def test_corner_guide_shows_three_colored_axes(page):
    """The x, y and z arrow colors must appear in the bottom right of the 3D view."""
    stage = page.locator(".jack-view .stage")
    stage.scroll_into_view_if_needed()
    box = stage.bounding_box()
    shot = page.screenshot(clip=dict(
        x=box["x"] + box["width"] - 165, y=box["y"] + box["height"] - 165, width=165, height=165))
    count = page.evaluate("""async data => {
        const image = new Image();
        image.src = "data:image/png;base64," + data;
        await image.decode();
        const canvas = document.createElement("canvas");
        canvas.width = image.width; canvas.height = image.height;
        const c = canvas.getContext("2d");
        c.drawImage(image, 0, 0);
        const px = c.getImageData(0, 0, canvas.width, canvas.height).data;
        return [[220, 38, 38], [22, 163, 74], [37, 99, 235]].map(want => {
            let n = 0;
            for (let i = 0; i < px.length; i += 4)
                if (want.every((v, k) => Math.abs(v - px[i + k]) < 30)) n += 1;
            return n;
        });
    }""", base64.b64encode(shot).decode())
    assert min(count) > 10, count


def test_graphs_and_explanations(page):
    main = page.locator(".jack-view .main")
    expect(page.get_by_test_id("total-L_b")).to_have_text(re.compile(r"Box is \d+ cm wide"))
    expect(page.get_by_text("Free body diagrams at t = 0")).to_be_visible()
    main.click()
    check_state(page, **running)
    main.click()
    expect(page.get_by_role("heading", name="Energy and momentum")).to_be_visible(timeout=60_000)
    expect(page.get_by_text("Fermi acceleration").filter(visible=True)).to_have_count(1)
    for tab in ("Position and angle", "Velocity", "Acceleration"):
        page.get_by_role("tab", name=tab, exact=True).click()
        expect(page.get_by_text("jack in box", exact=True).filter(visible=True).first).to_be_visible()
    # Ticking "Jack, in the world" adds its line to the same graphs
    before = page.locator(".js-plotly-plot .scatterlayer .trace").count()
    page.get_by_role("checkbox", name="Jack, in the world").click()
    expect(page.locator(".js-plotly-plot .scatterlayer .trace")).not_to_have_count(before, timeout=30_000)
    for title, words in (
        ("The first impact of this run", "Check: the kinetic energy was"),
        ("The physics, step by step", "5. The shaking and the acceleration it causes"),
        ("The constraints, and what changed", "Rules that changed"),
        ("Why the original numbers were so large", "Gravity doesn't scale"),
        ("Ideas for extending the model", "Turn off gravity"),
        ("How the sliders reach the equations", "SLIDER STEP"),
    ):
        page.get_by_role("button", name=title).click()
        expect(page.get_by_text(words).filter(visible=True).first).to_be_visible()
    expect(page.get_by_role("heading", name="How the program works")).to_be_visible()
    assert page.locator(".katex-error").count() == 0
    page.get_by_role("checkbox", name="Jack, in the world").click()
    page.locator(".jack-view .restart").click()
    check_state(page, **ready)


def test_phone_layout_puts_controls_above_the_view(page):
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(500)
    controls = page.get_by_test_id("controls").bounding_box()
    stage = page.locator(".jack-view .stage").bounding_box()
    button = page.locator(".jack-view .main").bounding_box()
    assert controls["y"] + controls["height"] <= button["y"] < stage["y"]
    assert stage["x"] >= 0 and stage["x"] + stage["width"] <= 390
    page.set_viewport_size({"width": 1300, "height": 900})


def test_view_was_never_rebuilt_and_no_errors(page):
    assert page.locator(".jack-view").get_attribute("data-mounts") == "1"
    assert page.problems == []


def test_apply_settings_previews_before_play(page):
    """Moving a slider changes nothing else until Apply settings; then the lines under the
    sliders and the free body diagram update while the simulation is still at Ready."""
    check_state(page, **ready)
    line = page.get_by_test_id("total-L_b")
    before = line.inner_text()
    diagram = page.get_by_text("Starts at rest (not turning)")
    expect(diagram).to_have_count(0)
    spin = page.locator("[role=slider]").nth(5)
    spin.evaluate("e => e.focus()")
    page.keyboard.press("End")  # largest box spin, 3 rad/s
    page.locator("[role=slider]").nth(3).evaluate("e => e.focus()")
    page.keyboard.press("Home")  # smallest box, 25 cm half-width
    page.wait_for_timeout(1000)
    assert line.inner_text() == before
    page.get_by_role("button", name="Apply settings").click()
    expect(line).to_contain_text("Box is 50 cm wide", timeout=30_000)
    expect(page.get_by_test_id("total-spin_0")).to_contain_text("3.0 rad/s counterclockwise")
    expect(page.get_by_text("3.0 rad/s counterclockwise (motion, not a force)")).to_be_visible()
    check_state(page, **ready)
    page.get_by_role("button", name="Reset to defaults").click()  # leave the page as found
    expect(line).to_contain_text("Box is 80 cm wide", timeout=30_000)
    assert page.problems == []
