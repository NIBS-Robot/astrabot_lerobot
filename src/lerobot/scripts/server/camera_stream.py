# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Serves the live robot camera feeds to a browser as MJPEG.

Used by ``robot_client --display_cameras``: the control loop pushes the latest frame of
every camera, and any browser can watch at ``http://<robot-host>:8081/``. Frames are
JPEG-encoded only while at least one browser is connected, so a closed tab costs nothing.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread

import cv2
import numpy as np

PORT = 8081
JPEG_QUALITY = 80


class CameraStreamServer:
    """Streams the latest JPEG of each camera on ``/stream/<name>``, index page on ``/``."""

    def __init__(self, camera_names: list[str], port: int = PORT):
        self.port = port
        self._names = list(camera_names)
        self._jpegs: dict[str, bytes] = {}
        self._seq: dict[str, int] = {}
        self._condition = Condition()
        self._viewers = 0

        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    images = "".join(
                        f'<div><img src="/stream/{name}" style="width:49%"><p>{name}</p></div>'
                        for name in server._names
                    )
                    body = (
                        "<html><body style='margin:0;background:#111;color:#eee;"
                        f"font-family:sans-serif'>{images}</body></html>"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/stream/"):
                    self._stream(self.path.removeprefix("/stream/"))
                else:
                    self.send_error(404)

            def _stream(self, name: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                server._viewers += 1
                seq = -1
                try:
                    while True:
                        new_seq, jpeg = server._next_frame(name, seq)
                        if jpeg is None or new_seq == seq:
                            continue
                        seq = new_seq
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode()
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass  # browser closed the tab
                finally:
                    server._viewers -= 1

            def log_message(self, *args):
                pass  # keep per-request lines out of the client log

        self._httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self._httpd.daemon_threads = True
        Thread(target=self._httpd.serve_forever, daemon=True).start()

    def publish(self, name: str, frame_rgb: np.ndarray) -> None:
        """Publishes the latest frame of one camera. Cheap no-op when nobody is watching."""
        if self._viewers <= 0:
            return
        ok, buf = cv2.imencode(
            ".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )
        if not ok:
            return
        with self._condition:
            self._jpegs[name] = buf.tobytes()
            self._seq[name] = self._seq.get(name, 0) + 1
            self._condition.notify_all()

    def _next_frame(self, name: str, last_seq: int) -> tuple[int, bytes | None]:
        """Blocks until a frame newer than ``last_seq`` was published (or 5 s pass)."""
        with self._condition:
            if self._seq.get(name, 0) == last_seq:
                self._condition.wait(timeout=5)
            return self._seq.get(name, 0), self._jpegs.get(name)

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
