#!/usr/bin/env python3
"""
serve_analysis.py

Serve analysis_out_v2 with a simple viewer:
- Home page: lists rooms and cases, showing Original vs Fused side-by-side
- Static file serving for images and folders

Open:
  http://<pi-ip>:8092/
"""

import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote


def guess_type(path: Path) -> str:
    p = path.name.lower()
    if p.endswith(".jpg") or p.endswith(".jpeg"):
        return "image/jpeg"
    if p.endswith(".png"):
        return "image/png"
    if p.endswith(".html"):
        return "text/html; charset=utf-8"
    return "application/octet-stream"


def html_escape(s: str) -> str:
    return (s.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace('"', "&quot;"))


def make_handler(root: Path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urlparse(self.path)
            req_path = unquote(u.path)

            # Prefer generated index.html if present
            if req_path in ("/", "/index.html"):
                idx = root / "index.html"
                if idx.exists():
                    data = idx.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._serve_dynamic_index()
                return

            # Serve directories with a simple listing
            fs_path = (root / req_path.lstrip("/")).resolve()
            if not str(fs_path).startswith(str(root.resolve())):
                self.send_response(403)
                self.end_headers()
                return

            if fs_path.is_dir():
                self._serve_dir(fs_path, req_path)
                return

            if fs_path.is_file():
                data = fs_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", guess_type(fs_path))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_response(404)
            self.end_headers()

        def _serve_dynamic_index(self):
            # fallback if index.html not present
            lines = []
            lines.append("<html><body style='font-family:sans-serif; max-width:1200px; margin:20px auto;'>")
            lines.append("<h2>Cosmo V2 Analysis</h2>")

            rooms = sorted([p for p in root.iterdir() if p.is_dir()])
            for room_dir in rooms:
                cases = sorted([p for p in room_dir.iterdir() if p.is_dir()])
                if not cases:
                    continue
                lines.append(f"<h3>{html_escape(room_dir.name)}</h3>")

                for case_dir in cases:
                    original = case_dir / "00_original.jpg"
                    fused = case_dir / "04_fused_overlay.jpg"
                    if not original.exists() or not fused.exists():
                        continue
                    rel = f"{room_dir.name}/{case_dir.name}"
                    lines.append("<div style='border:1px solid #ddd; border-radius:12px; padding:10px; margin:12px 0;'>")
                    lines.append(f"<div style='margin-bottom:8px;'><b>{html_escape(case_dir.name)}</b> "
                                 f"(<a href='/{rel}/'>open folder</a>)</div>")
                    lines.append("<div style='display:flex; gap:12px; flex-wrap:wrap;'>")
                    lines.append(f"<div style='flex:1; min-width:320px;'><div>Original</div>"
                                 f"<img src='/{rel}/00_original.jpg' style='width:100%; height:auto;'/></div>")
                    lines.append(f"<div style='flex:1; min-width:320px;'><div>Fused</div>"
                                 f"<img src='/{rel}/04_fused_overlay.jpg' style='width:100%; height:auto;'/></div>")
                    lines.append("</div></div>")

            lines.append("</body></html>")
            body = "\n".join(lines).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_dir(self, fs_dir: Path, req_path: str):
            items = sorted(fs_dir.iterdir())
            lines = []
            lines.append("<html><body style='font-family:sans-serif; max-width:1100px; margin:20px auto;'>")
            lines.append(f"<h3>Folder: /{html_escape(req_path.strip('/'))}</h3>")
            lines.append("<p><a href='/'>Back to index</a></p>")
            lines.append("<ul>")
            for p in items:
                name = p.name + ("/" if p.is_dir() else "")
                href = req_path.rstrip("/") + "/" + p.name + ("/" if p.is_dir() else "")
                lines.append(f"<li><a href='{href}'>{html_escape(name)}</a></li>")
            lines.append("</ul></body></html>")
            body = "\n".join(lines).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    return Handler


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Serve analysis_out_v2 over HTTP")
    here = Path(__file__).resolve().parent
    ap.add_argument("--root", default=str(here / "analysis_out_v2"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8092)
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    server = HTTPServer((args.host, args.port), make_handler(root))
    print(f"[serve] Root: {root}")
    print(f"[serve] Open: http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
