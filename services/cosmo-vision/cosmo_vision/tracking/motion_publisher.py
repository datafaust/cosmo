from time import monotonic
from typing import Optional

from ..mqttbus import MqttBus


class MotionPublisher:
    def __init__(
        self,
        bus: MqttBus,
        *,
        topic_key: str = "motion_cmd",
        ttl_ms: int = 400,
        source: str = "track",
    ) -> None:
        self._bus = bus
        self._topic_key = topic_key
        self._ttl_ms = int(ttl_ms)
        self._source = source

    def publish(
        self,
        *,
        v: float,
        omega: float,
        ts_mono_ms: Optional[int] = None,
        ttl_ms: Optional[int] = None,
        source: Optional[str] = None,
    ) -> None:
        ts = int(monotonic() * 1000.0) if ts_mono_ms is None else int(ts_mono_ms)
        payload = {
            "v": float(v),
            "omega": float(omega),
            "ts_mono_ms": ts,
            "ttl_ms": int(self._ttl_ms if ttl_ms is None else ttl_ms),
            "source": self._source if source is None else str(source),
        }
        self._bus.publish(self._topic_key, payload)
