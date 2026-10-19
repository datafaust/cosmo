import argparse
import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from time import monotonic, sleep
from typing import Optional

import paho.mqtt.client as mqtt
import serial
from dotenv import load_dotenv


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("motor-control")


def env_str(key: str, default: str) -> str:
    v = os.getenv(key, "")
    return v if v != "" else default


def env_int(key: str, default: int) -> int:
    v = os.getenv(key, "")
    try:
        return int(v) if v != "" else default
    except Exception:
        return default


def env_float(key: str, default: float) -> float:
    v = os.getenv(key, "")
    try:
        return float(v) if v != "" else default
    except Exception:
        return default


def env_bool(key: str, default: bool = False) -> bool:
    v = os.getenv(key, "")
    if v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


@dataclass(slots=True)
class MotionCmd:
    v: float
    omega: float
    ttl_ms: int
    source: str
    arrival_mono_ms: float
    ts_mono_ms: Optional[int]


class LatestCommandStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cmd: Optional[MotionCmd] = None

    def update_from_payload(self, payload: dict, default_ttl_ms: int) -> bool:
        try:
            v = float(payload.get("v"))
            omega = float(payload.get("omega"))
            if not math.isfinite(v) or not math.isfinite(omega):
                raise ValueError("nonfinite velocity")
        except Exception:
            self.clear()
            return False

        ttl_raw = payload.get("ttl_ms", default_ttl_ms)
        try:
            ttl_ms = int(ttl_raw)
        except Exception:
            ttl_ms = int(default_ttl_ms)

        source = str(payload.get("source", ""))
        ts_mono = payload.get("ts_mono_ms", None)
        try:
            ts_mono = int(ts_mono) if ts_mono is not None else None
        except Exception:
            ts_mono = None

        cmd = MotionCmd(
            v=v,
            omega=omega,
            ttl_ms=ttl_ms,
            source=source,
            arrival_mono_ms=monotonic() * 1000.0,
            ts_mono_ms=ts_mono,
        )
        with self._lock:
            self._cmd = cmd
        return True

    def clear(self) -> None:
        with self._lock:
            self._cmd = None

    def snapshot(self) -> Optional[MotionCmd]:
        with self._lock:
            return self._cmd


@dataclass(slots=True)
class Config:
    mqtt_host: str
    mqtt_port: int
    mqtt_user: str
    mqtt_pass: str
    mqtt_topic_cmd: str
    mqtt_topic_status: str
    status_hz: float
    uart_port: str
    uart_baud: int
    uart_hz: float
    uart_retry_s: float
    cmd_ttl_ms: int
    v_max: float
    w_max: float
    wheel_diameter_m: float
    wheel_track_width_m: float
    max_wheel_rpm: float
    uart_drive_fmt: str
    uart_stop_cmd: str


class Pacer:
    def __init__(self, period_s: float) -> None:
        self.period_s = float(period_s)
        self.next_t = monotonic()

    def wait(self, stop_event: threading.Event) -> bool:
        while True:
            now = monotonic()
            dt = self.next_t - now
            if dt > 0:
                if stop_event.wait(dt):
                    return False
                continue

            lag = now - self.next_t
            if lag >= self.period_s:
                missed = int(lag // self.period_s)
                self.next_t += missed * self.period_s

            self.next_t += self.period_s
            return True


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def velocity_to_drive(
    v: float, omega: float, diameter: float, track_width: float, max_rpm: float
) -> tuple[float, float]:
    if not all(math.isfinite(x) for x in (v, omega, diameter, track_width, max_rpm)):
        raise ValueError("velocity and wheel parameters must be finite")
    if diameter <= 0 or track_width <= 0 or max_rpm <= 0:
        raise ValueError("wheel parameters must be positive")

    rpm_left = (v - omega * track_width / 2) * 60 / (math.pi * diameter)
    rpm_right = (v + omega * track_width / 2) * 60 / (math.pi * diameter)
    if not math.isfinite(rpm_left) or not math.isfinite(rpm_right):
        raise ValueError("wheel RPM must be finite")
    scale = max(1.0, abs(rpm_left) / max_rpm, abs(rpm_right) / max_rpm)
    rpm_left /= scale
    rpm_right /= scale
    return (rpm_left + rpm_right) / (2 * max_rpm), (rpm_left - rpm_right) / (
        2 * max_rpm
    )


def normalize_format(s: str) -> str:
    s = s if s.endswith("\n") else s + "\n"
    return s


def build_config() -> Config:
    config = Config(
        mqtt_host=env_str("MQTT_HOST", "127.0.0.1"),
        mqtt_port=env_int("MQTT_PORT", 1883),
        mqtt_user=env_str("MQTT_USERNAME", ""),
        mqtt_pass=env_str("MQTT_PASSWORD", ""),
        mqtt_topic_cmd=env_str("MQTT_TOPIC_MOTION_CMD", "cosmo/motion/cmd"),
        mqtt_topic_status=env_str("MQTT_TOPIC_MOTION_GATEWAY_STATUS", "cosmo/motion/gateway_status"),
        status_hz=env_float("STATUS_HZ", 1.0),
        uart_port=env_str("UART_PORT", "/dev/serial0"),
        uart_baud=env_int("UART_BAUD", 115200),
        uart_hz=env_float("UART_HZ", 50.0),
        uart_retry_s=env_float("UART_RETRY_S", 2.0),
        cmd_ttl_ms=env_int("CMD_TTL_MS", 400),
        v_max=env_float("V_MAX", 0.10),
        w_max=env_float("W_MAX", 0.35),
        wheel_diameter_m=env_float("WHEEL_DIAMETER_M", 0.067),
        wheel_track_width_m=env_float("WHEEL_TRACK_WIDTH_M", 0.158),
        max_wheel_rpm=env_float("MAX_WHEEL_RPM", 100.0),
        uart_drive_fmt=normalize_format(env_str("UART_DRIVE_FMT", "DRV,{v:.2f},{omega:.2f}")),
        uart_stop_cmd=normalize_format(env_str("UART_STOP_CMD", "STOP")),
    )
    if any(
        not math.isfinite(x) or x <= 0
        for x in (
            config.wheel_diameter_m,
            config.wheel_track_width_m,
            config.max_wheel_rpm,
        )
    ):
        raise ValueError("wheel configuration must be positive and finite")
    return config


def mqtt_setup(config: Config, store: LatestCommandStore, stop_event: threading.Event, connected: threading.Event, force_stop: threading.Event) -> mqtt.Client:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="cosmo-motor-control")
    if config.mqtt_user:
        client.username_pw_set(config.mqtt_user, config.mqtt_pass)

    def on_connect(client, userdata, flags, reason_code, properties=None):
        if reason_code != 0:
            log.warning("MQTT connect failed rc=%s", reason_code)
            return
        connected.set()
        try:
            client.subscribe(config.mqtt_topic_cmd, qos=0)
        except Exception:
            pass
        log.info("MQTT connected %s:%s topic=%s", config.mqtt_host, config.mqtt_port, config.mqtt_topic_cmd)

    def on_disconnect(client, userdata, reason_code, properties=None):
        connected.clear()
        store.clear()
        force_stop.set()
        log.warning("MQTT disconnected rc=%s", reason_code)

    def on_message(client, userdata, msg):
        if msg.topic != config.mqtt_topic_cmd:
            return
        try:
            payload = json.loads((msg.payload or b"").decode("utf-8"))
        except Exception:
            store.clear()
            force_stop.set()
            return
        if not isinstance(payload, dict):
            store.clear()
            force_stop.set()
            return
        if not store.update_from_payload(payload, default_ttl_ms=config.cmd_ttl_ms):
            force_stop.set()

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.connect(config.mqtt_host, config.mqtt_port, keepalive=30)
    client.loop_start()
    return client


def uart_loop(
    config: Config,
    store: LatestCommandStore,
    stop_event: threading.Event,
    connected: threading.Event,
    force_stop: threading.Event,
    mqtt_client: mqtt.Client,
) -> None:
    ser: Optional[serial.Serial] = None

    pacer = Pacer(1.0 / max(1.0, float(config.uart_hz)))
    last_state_active: Optional[bool] = None
    last_status_t = 0.0
    uart_open_attempts = 0

    def try_open_serial() -> Optional[serial.Serial]:
        try:
            s = serial.Serial(config.uart_port, config.uart_baud, timeout=0.05, write_timeout=0.2)
            log.info("UART open %s @ %d", config.uart_port, config.uart_baud)
            return s
        except Exception as e:
            log.warning("UART open failed (%s). Will retry in %.1fs", e, config.uart_retry_s)
            return None

    def write_bytes(b: bytes) -> bool:
        nonlocal ser
        if ser is None:
            return False
        try:
            ser.write(b)
            return True
        except Exception as e:
            log.warning("UART write failed (%s). Closing and retrying.", e)
            try:
                ser.close()
            except Exception:
                pass
            ser = None
            return False

    def send_stop() -> None:
        if ser is None:
            return
        write_bytes(config.uart_stop_cmd.encode("ascii", errors="ignore"))

    while not stop_event.is_set():
        if ser is None:
            ser = try_open_serial()
            if ser is None:
                uart_open_attempts += 1
                if uart_open_attempts >= 3:
                    log.error("UART open failed %d times, exiting service.", uart_open_attempts)
                    stop_event.set()
                    break
                if stop_event.wait(max(0.2, config.uart_retry_s)):
                    break
                continue
            uart_open_attempts = 0

        if not pacer.wait(stop_event):
            break

        if force_stop.is_set():
            send_stop()
            force_stop.clear()

        now_ms = monotonic() * 1000.0
        cmd = store.snapshot()

        active = False
        v_cmd = 0.0
        w_cmd = 0.0
        source = ""
        ts_mono = None
        age_ms = None
        last_v = None
        last_omega = None

        if cmd is not None and connected.is_set():
            age_ms = now_ms - cmd.arrival_mono_ms
            ttl = int(cmd.ttl_ms) if cmd.ttl_ms is not None else config.cmd_ttl_ms
            if ttl > 0 and age_ms <= ttl:
                v_cmd = clamp(cmd.v, -config.v_max, config.v_max)
                w_cmd = clamp(cmd.omega, -config.w_max, config.w_max)
                source = cmd.source
                ts_mono = cmd.ts_mono_ms
                active = True
            last_v = cmd.v
            last_omega = cmd.omega
            if source == "":
                source = cmd.source
        elif cmd is not None:
            age_ms = now_ms - cmd.arrival_mono_ms
            last_v = cmd.v
            last_omega = cmd.omega
            source = cmd.source

        if active:
            throttle, turn = velocity_to_drive(
                v_cmd,
                w_cmd,
                config.wheel_diameter_m,
                config.wheel_track_width_m,
                config.max_wheel_rpm,
            )
            line = config.uart_drive_fmt.format(v=throttle, omega=turn)
            write_bytes(line.encode("ascii", errors="ignore"))
        else:
            send_stop()

        if last_state_active is None or last_state_active != active:
            last_state_active = active
            if active:
                log.info("cmd active v=%.3f omega=%.3f source=%s ts_mono_ms=%s", v_cmd, w_cmd, source, ts_mono)
            else:
                log.info("cmd stale -> STOP")

        if config.status_hz > 0:
            now = monotonic()
            if (now - last_status_t) >= (1.0 / config.status_hz):
                last_status_t = now
                status = {
                    "connected": bool(connected.is_set()),
                    "active": bool(active),
                    "last_source": source,
                    "last_v": float(last_v) if last_v is not None else None,
                    "last_omega": float(last_omega) if last_omega is not None else None,
                    "last_rx_age_ms": int(age_ms) if age_ms is not None else None,
                }
                try:
                    mqtt_client.publish(
                        config.mqtt_topic_status,
                        json.dumps(status),
                        qos=0,
                        retain=False,
                    )
                except Exception:
                    pass

    try:
        send_stop()
    except Exception:
        pass
    try:
        if ser is not None:
            ser.close()
    except Exception:
        pass


def main() -> None:
    load_dotenv("config.env", override=False)

    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="Run setup then exit (debug)")
    args = ap.parse_args()

    config = build_config()

    stop_event = threading.Event()
    connected = threading.Event()
    force_stop = threading.Event()
    store = LatestCommandStore()

    client = mqtt_setup(config, store, stop_event, connected, force_stop)

    if args.once:
        return

    try:
        uart_loop(config, store, stop_event, connected, force_stop, client)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        try:
            client.loop_stop()
        except Exception:
            pass
        try:
            client.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
