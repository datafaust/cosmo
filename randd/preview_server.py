# preview_server.py

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer, HTTPServer 
from threading import Lock, Condition, Thread
from time import monotonic, sleep
from urllib.parse import urlparse

# http server ----------
class FrameBuffer():
    def __init__(self):
        self.lock = Lock()
        self.cond = Condition(self.lock)
        self.jpg = None
        self.seq = 0
        self.watchers = 0
        self.last_access = monotonic()

    def touch(self):
        with self.lock:
            self.last_access = monotonic()

    def should_encode(self, idle_seconds=2.0) -> bool:
        now = monotonic()
        with self.lock:
            return (self.watchers > 0) or ((now - self.last_access) < idle_seconds)


    def add_watcher(self, delta):
        with self.lock:
            self.watchers = max(0, self.watchers + delta)
            self.last_access = monotonic()
            return self.watchers

    def update(self, jpg_bytes):
        with self.cond:
            self.jpg = jpg_bytes
            self.seq += 1
            self.cond.notify_all()

    def wait_for_new(self, last_seq, timeout = 2.0):
        with self.cond:
            while self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.jpg, self.seq


def make_preview_handler(framebuf: FrameBuffer):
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
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/stream.mjpg":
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

def start_preview_server(framebuf: FrameBuffer, host: str, port: int):
    server = ThreadingHTTPServer((host, port), make_preview_handler(framebuf))
    t = Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


if __name__ == "__main__":
    fb = FrameBuffer()
    start_preview_server(fb, host="127.0.0.1", port=8000)
    while True:
        sleep(1)
