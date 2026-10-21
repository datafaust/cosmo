from pathlib import Path
from types import SimpleNamespace
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "archive" / "navigation"))

from nav_controller_v1 import NavControllerV1  # noqa: E402
import navigation_prototype as nav  # noqa: E402


@pytest.mark.parametrize("args", [
    ["--escape-enable", "--escape-back-t", "-0.5"],
    ["--escape-enable"],
    ["--escape-back-t", "0.5"],
    [],
])
def test_escape_throttle_valid_cli_reaches_startup(monkeypatch, args):
    class StartupReached(Exception):
        pass

    def stop_startup():
        raise StartupReached

    monkeypatch.setattr(sys, "argv", ["navigation_prototype.py", *args])
    monkeypatch.setattr(nav, "LatestFrame", stop_startup)
    with pytest.raises(StartupReached):
        nav.main()


@pytest.mark.parametrize("throttle", ["0", "0.5"])
def test_escape_throttle_rejects_nonnegative_cli(
    monkeypatch, capsys, throttle
):
    monkeypatch.setattr(sys, "argv", [
        "navigation_prototype.py", "--escape-enable", "--escape-back-t",
        throttle,
    ])
    with pytest.raises(SystemExit) as exc:
        nav.main()
    assert exc.value.code == 2
    assert (
        "--escape-back-t must be negative when --escape-enable is set"
        in capsys.readouterr().err
    )


def test_controller_commands_stay_normalized_and_match_v5_turn_direction():
    controller = NavControllerV1(escape_enable=False)
    metrics = {"status": "ok", "best_open": 0.8, "confidence": 0.5, "best_zone": "R"}
    for bias, expected_turn in ((1.0, 0.6), (-1.0, -0.6), (0.0, 0.0)):
        metrics["turn_bias"] = bias
        throttle, turn, _ = controller.update(metrics)
        assert throttle == 0.14
        assert turn == expected_turn
        assert abs(throttle) + abs(turn) <= 1.0
        left, right = throttle + turn, throttle - turn  # v5 firmware mix
        if bias > 0:
            assert left > right  # clockwise / right
        elif bias < 0:
            assert left < right  # counterclockwise / left
        else:
            assert left == right


def test_uart_command_stops_when_missing_or_stale_then_resumes(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(nav.time, "monotonic", lambda: now[0])
    latest = nav.LatestCmd()
    assert nav.uart_command(latest, 400) == b"STOP\n"

    latest.set(0.14, 0.60)
    assert nav.uart_command(latest, 400) == b"DRV,0.14,0.60\n"
    now[0] += 0.401
    assert nav.uart_command(latest, 400) == b"STOP\n"

    latest.set(0.14, -0.60)
    assert nav.uart_command(latest, 400) == b"DRV,0.14,-0.60\n"


def test_preview_only_does_not_open_uart(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", None)
    assert nav.start_uart_threads(
        SimpleNamespace(uart_enable=False),
        nav.LatestCmd(),
        nav.LatestTof(),
        threading.Event(),
    ) == (None, None, None)


def test_uart_sender_sends_stop_on_shutdown(monkeypatch):
    stop = threading.Event()
    writes = []

    class FakeSerial:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def read(self, _size):
            return b""

        def write(self, data):
            writes.append(data)
            if data.startswith(b"DRV,"):
                stop.set()

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=FakeSerial))
    latest = nav.LatestCmd()
    latest.set(0.14, 0.0)
    args = SimpleNamespace(
        uart_enable=True,
        uart_port="fake",
        uart_baud=115200,
        uart_hz=100.0,
        cmd_stale_ms=400,
    )
    serial, rx_thread, send_thread = nav.start_uart_threads(
        args, latest, nav.LatestTof(), stop
    )
    send_thread.join(timeout=1)
    rx_thread.join(timeout=1)
    assert not send_thread.is_alive()
    assert writes == [b"DRV,0.14,0.00\n", b"STOP\n"]
    assert serial.closed


def test_uart_diagnostic_records_only_emitted_command(monkeypatch):
    stop = threading.Event()
    emitted = []

    class FakeSerial:
        def __init__(self, *args, **kwargs):
            pass

        def read(self, _size):
            return b""

        def write(self, command):
            if command.startswith(b"DRV,"):
                stop.set()
            return len(command)

        def close(self):
            pass

    class Diagnostic:
        def uart_sent(self, command):
            emitted.append(command)

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=FakeSerial))
    latest = nav.LatestCmd()
    latest.set(0.0, 0.0)
    args = SimpleNamespace(uart_enable=True, uart_port="fake", uart_baud=115200,
                           uart_hz=100.0, cmd_stale_ms=400)
    _, rx_thread, send_thread = nav.start_uart_threads(
        args, latest, nav.LatestTof(), stop, Diagnostic()
    )
    send_thread.join(timeout=1)
    rx_thread.join(timeout=1)
    assert emitted == [b"DRV,0.00,0.00\n"]
