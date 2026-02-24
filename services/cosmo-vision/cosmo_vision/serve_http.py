# cosmo-vision/cosmo_vision/serve_http.py
from typing import Optional

from .framebuffer import FrameBuffer
from .hud import HudPoller
from .utilities import overlay_hud_lines
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import sleep
from urllib.parse import urlparse


def make_preview_handler(framebuf: FrameBuffer, hud_poller: Optional[HudPoller], hud_quality: int):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path

            if path == "/" or path == "/index.html":
                html = ("""
<!doctype html>
<html>
  <head><meta charset="utf-8"><title>Cosmo Camera Preview</title></head>
  <body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
    <div style="padding:10px">
      Cosmo Camera Preview (faces + objects + HUD)
    </div>
    <img src="/stream.mjpg" style="max-width:100vw;max-height:90vh;display:block;margin:auto"/>
    <div style="padding:10px;font-size:12px;opacity:0.7">
      <a href="/stream.mjpg" style="color:#8cf">/stream.mjpg</a> |
      <a href="/snapshot.jpg" style="color:#8cf">/snapshot.jpg</a>
    </div>
  </body>
</html>
""").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/snapshot.jpg":
                framebuf.touch()
                jpg, _ = framebuf.wait_for_new(-1, timeout=1.0)
                if not jpg:
                    self.send_error(503, "No frame yet")
                    return
                if hud_poller:
                    lines = hud_poller.lines()
                    hud_jpg = overlay_hud_lines(jpg, lines, quality=hud_quality) if lines else None
                    if hud_jpg:
                        jpg = hud_jpg
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/stream.mjpg":
                print("New stream client connected")
                framebuf.add_watcher(+1)
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                last_seq = -1
                try:
                    while True:
                        jpg, seq = framebuf.wait_for_new(last_seq, timeout=2.0)
                        if not jpg:
                            sleep(0.05)
                            continue
                        last_seq = seq
                        if hud_poller:
                            lines = hud_poller.lines()
                            hud_jpg = overlay_hud_lines(jpg, lines, quality=hud_quality) if lines else None
                            if hud_jpg:
                                jpg = hud_jpg

                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("utf-8"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
                finally:
                    framebuf.add_watcher(-1)

            self.send_error(404, "Not found")

        def log_message(self, fmt, *args):
            return

    return Handler


def start_preview_server(framebuf: FrameBuffer, host: str, port: int, *, hud_poller: Optional[HudPoller] = None, hud_quality: int = 75):
    server = ThreadingHTTPServer((host, port), make_preview_handler(framebuf, hud_poller, hud_quality))
    t = Thread(target=server.serve_forever, daemon=True)
    t.start()
    print("server started at http://{}:{}".format(host, port))
    return server
