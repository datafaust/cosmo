import logging
import threading
import time
from typing import Optional


log = logging.getLogger("vision.track.uart")


class UartMotionPublisher:
    __slots__ = (
        "_enabled",
        "_port",
        "_baud",
        "_read_timeout_s",
        "_write_timeout_s",
        "_period_s",
        "_lock",
        "_v",
        "_omega",
        "_thread",
        "_ser",
    )

    def __init__(
        self,
        *,
        enabled: bool,
        port: str,
        baud: int,
        hz: float,
        read_timeout_s: float,
        write_timeout_s: float,
        stop: threading.Event,
    ) -> None:
        self._enabled = bool(enabled)
        self._port = str(port)
        self._baud = int(baud)
        self._read_timeout_s = max(0.0, float(read_timeout_s))
        self._write_timeout_s = max(0.0, float(write_timeout_s))
        self._period_s = 1.0 / max(1.0, float(hz))
        self._lock = threading.Lock()
        self._v = 0.0
        self._omega = 0.0
        self._thread: Optional[threading.Thread] = None
        self._ser = None

        if self._enabled:
            self._start_sender(stop)

    def publish(self, v: float, omega: float) -> None:
        if not self._enabled:
            return
        with self._lock:
            self._v = float(v)
            self._omega = float(omega)

    def stop(self) -> None:
        self.publish(0.0, 0.0)

    def _start_sender(self, stop: threading.Event) -> None:
        try:
            import serial
        except Exception as exc:
            self._enabled = False
            log.warning("track uart disabled: missing pyserial (%s)", exc)
            return

        try:
            self._ser = serial.Serial(
                self._port,
                self._baud,
                timeout=self._read_timeout_s,
                write_timeout=self._write_timeout_s,
            )
        except Exception as exc:
            self._enabled = False
            log.warning("track uart disabled: open failed port=%s baud=%s (%s)", self._port, self._baud, exc)
            return

        def send_loop() -> None:
            assert self._ser is not None
            while not stop.is_set():
                with self._lock:
                    v = self._v
                    omega = self._omega
                try:
                    self._ser.write(f"DRV,{v:.2f},{omega:.2f}\n".encode("ascii"))
                except Exception:
                    break
                time.sleep(self._period_s)

            try:
                self._ser.write(b"STOP\n")
            except Exception:
                pass
            try:
                self._ser.close()
            except Exception:
                pass

        self._thread = threading.Thread(target=send_loop, name="track_uart_send", daemon=True)
        self._thread.start()
