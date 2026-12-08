"""Real delayed HTTP proxy for timeout fault injection against loopback test services."""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import requests


@contextmanager
def delayed_opensearch():
    forwarded, release = Event(), Event()

    class DelayedHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            response = requests.post(
                "http://127.0.0.1:58001" + self.path, data=body, headers={"Content-Type": "application/json"}, timeout=5
            )
            response.raise_for_status()
            forwarded.set()
            release.wait(timeout=2)
            try:
                self.send_response(response.status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(response.content)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # The client deliberately times out before the response.

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), DelayedHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", forwarded
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
