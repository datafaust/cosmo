from __future__ import annotations

import threading
from typing import List, Optional

import requests


class HudPoller:
    def __init__(self, url: str, hz: float = 5.0, max_lines: int = 12, timeout_s: float = 0.25):
        self.url = url
        self.period = 1.0 / float(hz) if hz > 0 else 0.2
        self.max_lines = max_lines
        self.timeout_s = timeout_s

        self._lines: List[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._sess = requests.Session()

    def start(self) -> None:
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=1.0)
        try:
            self._sess.close()
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                r = self._sess.get(self.url, timeout=self.timeout_s)
                if r.status_code == 200:
                    data = r.json()
                    lines = data.get("lines") or []
                    with self._lock:
                        self._lines = [str(x) for x in lines][: self.max_lines]
            except Exception:
                pass

            self._stop.wait(self.period)

    def lines(self) -> List[str]:
        with self._lock:
            return list(self._lines)
