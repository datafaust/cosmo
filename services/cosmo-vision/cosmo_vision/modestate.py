from dataclasses import dataclass
from typing import Optional, Dict, Any
import threading
from time import time

@dataclass
class VisionMode:
    enabled: bool = False
    mode: str = "idle"
    ts: float = 0.0
    request_id: Optional[str] = None
    session_id: Optional[str] = None
    corr_id: Optional[str] = None

class ModeState:
    def __init__(self, default: VisionMode):
        self._lock = threading.Lock()
        self._mode = default

    def update_from_payload(self, p: Dict[str, Any]) -> VisionMode:
        with self._lock:
            self._mode = VisionMode(
                enabled=bool(p.get("enabled", False)),
                mode=str(p.get("mode") or "idle"),
                ts=float(p.get("ts") or time()),
                request_id=p.get("request_id"),
                session_id=p.get("session_id"),
                corr_id=p.get("corr_id"),
            )
            return self._mode

    def snapshot(self) -> VisionMode:
        with self._lock:
            return self._mode