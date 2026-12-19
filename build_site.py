"""Build the static website in dist/. Run with: .venv/bin/python build_site.py

    dist/index.html     the 3D app, exported from jack_3d.py
    dist/2d/            the 2D write-up and its video (the notebook itself stays on GitHub)

A navigation bar linking the two pages is added to both.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"

# Shown until the app's widget appears. marimo's own screen does not explain the wait.
LOADING = """
<div id="jack-loading" role="status" style="position:fixed;inset:auto 0 18vh;z-index:9999;
     text-align:center;padding:0 24px;font:16px/1.5 system-ui,sans-serif;pointer-events:none">
  <strong>Loading the jack-in-a-box simulation</strong><br>
  The first visit downloads Python and its packages, which can take about 30 seconds.
</div>
<script>
  const jackTimer = setInterval(() => {
    if (document.querySelector("marimo-anywidget")) {
      document.getElementById("jack-loading").remove();
      clearInterval(jackTimer);
    }
  }, 200);
</script>
"""

NAV_STYLE = """
<style>
  .site-nav { position: sticky; top: 0; z-index: 10000; display: flex; gap: 4px; align-items: center;
    padding: 8px 16px; background: #0F172A; font: 600 15px/1 system-ui, sans-serif; }
  .site-nav .name { color: #CBD5E1; margin-right: 12px; font-weight: 500; }
  .site-nav a { color: #E2E8F0; text-decoration: none; padding: 9px 14px; border-radius: 6px;
    min-height: 36px; display: inline-flex; align-items: center; }
  .site-nav a:hover { background: #1E293B; }
  .site-nav a[aria-current="page"] { background: #F8FAFC; color: #0F172A; }
  .site-nav a:focus-visible { outline: 3px solid #F59E0B; outline-offset: 2px; }
</style>
"""


def nav(current, to_root):
    """The bar at the top of every page. `to_root` is the path back to dist/."""
    links = [("3d", f"{to_root}index.html", "3D simulation"), ("2d", f"{to_root}2d/", "2D simulation")]
    items = "".join(
        f'<a href="{href}"{" aria-current=\"page\"" if key == current else ""}>{text}</a>'
        for key, href, text in links
    )
    return f'<nav class="site-nav" aria-label="Pages"><span class="name">Jack in the Box</span>{items}</nav>'


def build_3d():
    # marimo looks for `uv` on the PATH; it is installed beside this Python
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(
        [sys.executable, "-m", "marimo", "export", "html-wasm", "jack_3d.py",
         "-o", "dist", "--mode", "run", "-f"],
        cwd=ROOT, env=env, check=True,
    )
    index = DIST / "index.html"
    page = index.read_text()
    head, closing, tail = page.rpartition("</body>")
    if not closing or "<body" not in head:
        sys.exit("dist/index.html has no <body>, so the navigation bar was not added")
    start = head.index(">", head.index("<body")) + 1
    head = head[:start] + NAV_STYLE + nav("3d", "") + head[start:]
    index.write_text(head + LOADING + closing + tail)
    (DIST / "CLAUDE.md").unlink(missing_ok=True)  # marimo's notes for AI tools
    if not (DIST / ".nojekyll").exists():
        sys.exit("dist/.nojekyll is missing; GitHub Pages needs it")


def build_2d():
    out = DIST / "2d"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "site" / "2d", out)
    page = (out / "index.html").read_text()
    for marker, value in (("<!-- SITE_NAV_STYLE -->", NAV_STYLE), ("<!-- SITE_NAV -->", nav("2d", "../"))):
        if page.count(marker) != 1:
            sys.exit(f"site/2d/index.html must contain {marker} exactly once")
        page = page.replace(marker, value)
    (out / "index.html").write_text(page)
    for name in ("jack_2d.mp4", "poster.png", "graphs.png", "frames.png"):
        if not (out / "media" / name).exists():
            sys.exit(f"site/2d/media/{name} is missing")


def main():
    build_3d()
    build_2d()


if __name__ == "__main__":
    main()
