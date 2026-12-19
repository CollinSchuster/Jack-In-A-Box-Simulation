"""Open the built website in a browser. Works from any folder; press Ctrl+C to stop."""
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DIST = Path(__file__).resolve().parent / "dist"


def main():
    if not (DIST / "index.html").exists():
        sys.exit("The website has not been built yet. Run build_site.py first.")
    # Port 0 picks any free port, so another running server cannot get in the way
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=DIST))
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Serving {DIST}\nOpen {url}   (Ctrl+C to stop)", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
