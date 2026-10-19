import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosmo_motor_control import motor_control as motor  # noqa: E402


DIAMETER = 0.067
TRACK_WIDTH = 0.158
MAX_RPM = 100.0


def drive(v, omega):
    return motor.velocity_to_drive(v, omega, DIAMETER, TRACK_WIDTH, MAX_RPM)


def wheel_commands(throttle, turn):
    return (throttle + turn) * MAX_RPM, (throttle - turn) * MAX_RPM


def test_zero_velocity():
    assert drive(0, 0) == (0, 0)


@pytest.mark.parametrize("v", [0.1, -0.1])
def test_straight_motion_has_equal_wheel_commands(v):
    throttle, turn = drive(v, 0)
    left, right = wheel_commands(throttle, turn)
    assert left == pytest.approx(right)
    assert left == pytest.approx(v * 60 / (math.pi * DIAMETER))
    assert turn == 0


@pytest.mark.parametrize("omega,expected_sign", [(0.35, -1), (-0.35, 1)])
def test_angular_direction(omega, expected_sign):
    throttle, turn = drive(0, omega)
    assert throttle == 0
    assert turn * expected_sign > 0


def test_combined_motion_reference():
    throttle, turn = drive(0.10, 0.50)
    left, right = wheel_commands(throttle, turn)
    assert throttle == pytest.approx(0.285, abs=0.001)
    assert turn == pytest.approx(-0.113, abs=0.001)
    assert 0 < left < right
    assert left == pytest.approx(
        (0.10 - 0.50 * TRACK_WIDTH / 2) * 60 / (math.pi * DIAMETER)
    )
    assert right == pytest.approx(
        (0.10 + 0.50 * TRACK_WIDTH / 2) * 60 / (math.pi * DIAMETER)
    )


def test_wheel_rpm_saturation_preserves_ratio():
    left, right = wheel_commands(*drive(1.0, 2.0))
    requested_left = (1.0 - 2.0 * TRACK_WIDTH / 2) * 60 / (math.pi * DIAMETER)
    requested_right = (1.0 + 2.0 * TRACK_WIDTH / 2) * 60 / (math.pi * DIAMETER)
    assert right == pytest.approx(MAX_RPM)
    assert left / right == pytest.approx(requested_left / requested_right)


@pytest.mark.parametrize(
    "values",
    [
        (math.nan, 0, DIAMETER, TRACK_WIDTH, MAX_RPM),
        (0, math.inf, DIAMETER, TRACK_WIDTH, MAX_RPM),
        (0, 0, 0, TRACK_WIDTH, MAX_RPM),
        (0, 0, DIAMETER, -1, MAX_RPM),
        (0, 0, DIAMETER, TRACK_WIDTH, 0),
        (0, 0, math.nan, TRACK_WIDTH, MAX_RPM),
        (0, 0, DIAMETER, math.inf, MAX_RPM),
        (0, 0, DIAMETER, TRACK_WIDTH, math.nan),
    ],
)
def test_conversion_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        motor.velocity_to_drive(*values)


@pytest.mark.parametrize(
    "key,value",
    [
        ("WHEEL_DIAMETER_M", "0"),
        ("WHEEL_TRACK_WIDTH_M", "nan"),
        ("MAX_WHEEL_RPM", "inf"),
    ],
)
def test_config_rejects_invalid_wheel_values(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        motor.build_config()


def test_uart_loop_keeps_physical_velocity_limits(monkeypatch):
    config = motor.build_config()
    config.status_hz = 0
    assert (config.v_max, config.w_max) == (0.10, 0.35)
    assert (
        config.wheel_diameter_m,
        config.wheel_track_width_m,
        config.max_wheel_rpm,
    ) == (DIAMETER, TRACK_WIDTH, MAX_RPM)
    store = motor.LatestCommandStore()
    assert store.update_from_payload({"v": 1.0, "omega": 1.0}, config.cmd_ttl_ms)
    writes = []

    class FakeSerial:
        def write(self, data):
            writes.append(data)

        def close(self):
            pass

    class OneTickPacer:
        def __init__(self, period_s):
            self.ticks = 0

        def wait(self, stop_event):
            self.ticks += 1
            return self.ticks == 1

    monkeypatch.setattr(motor.serial, "Serial", lambda *args, **kwargs: FakeSerial())
    monkeypatch.setattr(motor, "Pacer", OneTickPacer)
    connected = threading.Event()
    connected.set()
    motor.uart_loop(
        config, store, threading.Event(), connected, threading.Event(), None
    )
    throttle, turn = drive(config.v_max, config.w_max)
    assert writes[0] == config.uart_drive_fmt.format(v=throttle, omega=turn).encode(
        "ascii"
    )
    assert writes[-1] == config.uart_stop_cmd.encode("ascii")


@pytest.mark.parametrize(
    "payload",
    [
        b"{bad json",
        b"[]",
        b'{"v":"nan","omega":0}',
        b'{"v":0,"omega":"inf"}',
        b'{"v":"bad","omega":0}',
    ],
)
def test_invalid_incoming_command_clears_active_motion(monkeypatch, payload):
    config = motor.build_config()
    store = motor.LatestCommandStore()
    assert store.update_from_payload({"v": 0.1, "omega": 0}, config.cmd_ttl_ms)
    force_stop = threading.Event()

    class FakeClient:
        def connect(self, *args, **kwargs):
            pass

        def loop_start(self):
            pass

    client = FakeClient()
    monkeypatch.setattr(motor.mqtt, "Client", lambda *args, **kwargs: client)
    motor.mqtt_setup(config, store, threading.Event(), threading.Event(), force_stop)
    client.on_message(
        client, None, SimpleNamespace(topic=config.mqtt_topic_cmd, payload=payload)
    )
    assert store.snapshot() is None
    assert force_stop.is_set()
