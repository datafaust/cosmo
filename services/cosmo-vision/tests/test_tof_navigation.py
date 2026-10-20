from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "archive" / "navigation"))

from nav_controller_v1 import NavControllerV1  # noqa: E402
from nav_decision_v2 import NavDecisionV2  # noqa: E402
from tof_obstacle import LatestTof, TofObstacle, parse_tof_line  # noqa: E402


def floor_frame():
    # Representative row gradient at a low mounting height, not calibration.
    distances = [
        value for value in (1100, 950, 800, 650, 510, 400, 310, 260) for _ in range(8)
    ]
    return distances, [5] * 64


def reading(distances, statuses, stamp):
    return (distances, statuses), 0, stamp


def test_clear_floor_including_close_bottom_row():
    detector = TofObstacle()
    distances, statuses = floor_frame()
    for stamp in (1, 2):
        info = detector.evaluate(reading(distances, statuses, stamp))
        assert info["state"] == "ready"
        assert not info["candidate"]
        assert not info["obstacle"]
    metrics = {
        "status": "ok",
        "best_open": 0.8,
        "confidence": 0.0,
        "turn_bias": 0.0,
        "best_zone": "C",
    }
    assert NavControllerV1(tof_enable=True).update(metrics, tof=info)[0] > 0


def test_clear_corridor_without_floor_reference_permits_forward():
    distances = [1150] * 64
    statuses = [0 if col in (0, 1, 6, 7) else 5 for row in range(8) for col in range(8)]
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "ready"
    assert info["floor_mm"] is None
    assert info["corridor_mm"] == 1150
    assert not info["candidate"] and not info["obstacle"]
    metrics = {
        "status": "ok",
        "best_open": 0.98,
        "confidence": 0.5,
        "turn_bias": 0.0,
        "best_zone": "C",
    }
    throttle, _, ctrl = NavControllerV1(tof_enable=True, base_fwd=0.35).update(
        metrics, tof=info
    )
    assert throttle == 0.35 and ctrl["reason"] == "drive_turn"


def test_floorless_corridor_requires_valid_far_return_in_every_central_zone():
    distances = [1150] * 64
    statuses = [0 if col in (0, 1, 6, 7) else 5 for row in range(8) for col in range(8)]
    statuses[3 * 8 + 3] = 0
    assert TofObstacle().evaluate(reading(distances, statuses, 1))["state"] == "invalid"
    statuses[3 * 8 + 3] = 5
    distances[3 * 8 + 3] = 300
    assert TofObstacle().evaluate(reading(distances, statuses, 1))["state"] == "invalid"


@pytest.mark.parametrize(
    "zones,distance",
    [
        ([(3, 3), (3, 4), (4, 3), (4, 4)], 300),  # 16 x 10 cm box
        ([(3, 3), (3, 4)], 300),  # 7 x 9 cm object
        ([(7, 3), (7, 4)], 190),  # 4 x 4 cm cube in row 8
    ],
)
def test_objects_confirm_on_distinct_frames_and_stop_forward(zones, distance):
    distances, statuses = floor_frame()
    for row, col in zones:
        distances[row * 8 + col] = distance
    detector = TofObstacle()
    controller = NavControllerV1(tof_enable=True, escape_enable=True)
    metrics = {
        "status": "ok",
        "best_open": 0.8,
        "confidence": 0.5,
        "turn_bias": 0.0,
        "best_zone": "C",
    }
    first = detector.evaluate(reading(distances, statuses, 1))
    assert first["candidate"] and not first["obstacle"]
    assert controller.update(metrics, tof=first)[0] == 0.0
    assert not detector.evaluate(reading(distances, statuses, 1))["obstacle"]
    second = detector.evaluate(reading(distances, statuses, 2))
    assert second["obstacle"] and second["nearest_mm"] == distance
    throttle, _, info = controller.update(metrics, tof=second)
    assert throttle < 0 and info["reason"] == "enter_escape_tof"


def test_weak_status_and_isolated_near_floor_zone():
    distances, statuses = floor_frame()
    distances[3 * 8 + 3] = distances[3 * 8 + 4] = 300
    statuses[3 * 8 + 3] = 6
    statuses[3 * 8 + 4] = 9
    assert not TofObstacle().evaluate(reading(distances, statuses, 1))["candidate"]
    statuses[3 * 8 + 3] = 5
    assert TofObstacle().evaluate(reading(distances, statuses, 1))["candidate"]
    statuses[3 * 8 + 4] = 0
    assert not TofObstacle().evaluate(reading(distances, statuses, 1))["candidate"]


def test_near_return_without_floor_reference_is_invalid():
    distances, statuses = floor_frame()
    for col in (0, 1, 6, 7):
        statuses[7 * 8 + col] = 0
    distances[7 * 8 + 3] = 180
    assert TofObstacle().evaluate(reading(distances, statuses, 1))["state"] == "invalid"


@pytest.mark.parametrize(
    "snapshot,state",
    [
        ((None, None, None), "unavailable"),
        ((floor_frame(), 501, 1), "stale"),
        ((([0] * 64, [0] * 64), 0, 1), "invalid"),
    ],
)
def test_missing_stale_invalid_inhibit_forward_without_escape(snapshot, state):
    info = TofObstacle().evaluate(snapshot)
    assert info["state"] == state
    metrics = {
        "status": "ok",
        "best_open": 0.8,
        "confidence": 0.0,
        "turn_bias": 0.0,
        "best_zone": "C",
    }
    throttle, _, ctrl = NavControllerV1(tof_enable=True, escape_enable=True).update(
        metrics, tof=info
    )
    assert throttle == 0.0 and ctrl["reason"] == "tof_unavailable"
    assert NavControllerV1(tof_enable=False).update(metrics, tof=info)[0] > 0


def test_uart_frame_parser_and_malformed_frame():
    distances, statuses = floor_frame()
    distance_hex = "".join(f"{d:04X}" for d in distances)
    status_hex = "".join(f"{s:02X}" for s in statuses)
    line = f"TOF,123,{distance_hex},{status_hex}"
    assert parse_tof_line(line) == (123, distances, statuses)
    latest = LatestTof()
    latest.update_line(line)
    assert latest.snapshot()[0] == (distances, statuses)
    with pytest.raises(ValueError):
        latest.update_line("TOF,124,broken,frame")
    assert TofObstacle().evaluate(latest.snapshot())["state"] == "invalid"


def test_camera_decision_and_turn_still_work():
    frame = np.full((120, 160, 3), (80, 90, 100), dtype=np.uint8)
    metrics = NavDecisionV2().analyze(frame)
    assert metrics["status"] == "ok"
    assert metrics["best_zone"] in ("L", "C", "R")
    assert NavControllerV1(tof_enable=False).update(metrics)[0] > 0
