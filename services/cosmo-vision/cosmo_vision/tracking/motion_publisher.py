from time import time
from typing import Optional

from ..mqttbus import MqttBus


class MotionPublisher:
    __slots__ = ("_bus", "_topic", "_src")

    def __init__(self, bus: MqttBus, *, topic: str, src: str = "vision_track") -> None:
        self._bus = bus
        self._topic = str(topic)
        self._src = str(src)

    def publish(self, v: float, omega: float, ts_ms: Optional[int] = None) -> None:
        if ts_ms is None:
            ts_ms = int(time() * 1000.0)
        payload = {
            "v": float(v),
            "omega": float(omega),
            "src": self._src,
            "ts_ms": int(ts_ms),
        }
        self._bus.publish(self._topic, payload)

    def stop(self, ts_ms: Optional[int] = None) -> None:
        self.publish(0.0, 0.0, ts_ms=ts_ms)
