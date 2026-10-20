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


def lower_floor_frame():
    # Side returns occur only in rows 6 and 7; distant center returns can be weak.
    distances = [1150] * 64
    statuses = [5 if col in range(2, 6) else 0 for row in range(8) for col in range(8)]
    for row, distance in ((6, 300), (7, 290)):
        for col in range(8):
            distances[row * 8 + col] = distance
            statuses[row * 8 + col] = 5 if col % 2 else 9
    return distances, statuses


def test_two_lower_floor_rows_permit_clear_with_valid_center():
    distances, statuses = lower_floor_frame()
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "ready"
    assert info["reason"] == "clear"
    assert info["floor_rows_valid"] == 2
    assert info["floor_rows_required"] == 2
    assert info["floor_rows_mask"] == 0b11000000
    assert info["floor_mm"] == 290
    assert info["corridor_mm"] == 290
    assert info["center_valid"] == 32
    assert info["center_near"] == 8
    assert info["center_missing"] == 0
    assert not info["obstacle"]


def test_partial_floor_and_missing_center_return_have_distinct_diagnostics():
    distances, statuses = lower_floor_frame()
    statuses[2 * 8 + 3] = 0
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["reason"] == "clear"
    assert info["center_valid"] == 31
    assert info["center_missing_rows_mask"] == 1 << 2
    assert info["floor_mm"] == 290
    statuses[7 * 8 + 3] = 0
    info = TofObstacle().evaluate(reading(distances, statuses, 2))
    assert info["center_near"] == 7
    assert info["center_missing"] == 2


def measured_floor_frame():
    # Three lower rows see side floor; upper central returns are mostly missing.
    distances = [1150] * 64
    statuses = [0] * 64
    for row in (5, 6, 7):
        for col in (0, 1, 6, 7):
            distances[row * 8 + col] = 290
            statuses[row * 8 + col] = 5
    for row, cols in ((5, (2, 3, 4)), (6, (2, 3, 4, 5)),
                      (7, (2, 3, 4, 5))):
        for col in cols:
            distances[row * 8 + col] = 295 if row == 7 else 1150
            statuses[row * 8 + col] = 5
    return distances, statuses


def test_measured_floor_geometry_is_clear_with_missing_upper_returns():
    distances, statuses = measured_floor_frame()
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "ready"
    assert info["reason"] == "clear"
    assert info["floor_rows_valid"] == 3
    assert info["floor_rows_mask"] == 0b11100000
    assert info["center_valid"] == 11
    assert info["center_near"] == 4
    assert info["center_near_rows_mask"] == 1 << 7
    assert info["center_missing_rows_mask"] == 0b00111111
    assert not info["candidate"]

    # Losing one referenced floor row still leaves enough measured coverage.
    for col in (0, 1, 6, 7):
        statuses[5 * 8 + col] = 0
    info = TofObstacle().evaluate(reading(distances, statuses, 2))
    assert info["state"] == "ready"
    assert info["floor_rows_valid"] == 2


def test_normal_lower_floor_gradient_remains_clear():
    distances, statuses = measured_floor_frame()
    for row, floor in ((5, 300), (6, 285), (7, 275)):
        for col in range(8):
            if statuses[row * 8 + col] in (5, 6, 9):
                distances[row * 8 + col] = floor
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "ready"
    assert info["reason"] == "clear"
    assert info["floor_mm"] == 275
    assert info["floor_rows_valid"] == 3


@pytest.mark.parametrize("distance", [235, 150, 75, 32])
def test_close_object_filling_view_cannot_be_its_own_floor(distance):
    distances = [distance + 5 if col in (0, 1, 6, 7) else distance
                 for row in range(8) for col in range(8)]
    info = TofObstacle().evaluate(reading(distances, [5] * 64, 1))
    assert info["state"] == "invalid"
    assert info["reason"] == "unreferenced_near_return"
    assert info["corridor_mm"] == distance
    assert info["floor_rows_mask"] == 255
    assert info["floor_mm"] is None


def test_measured_floor_small_bottom_obstacle_confirms():
    distances, statuses = measured_floor_frame()
    distances[7 * 8 + 3] = distances[7 * 8 + 4] = 190
    detector = TofObstacle()
    first = detector.evaluate(reading(distances, statuses, 1))
    assert first["state"] == "ready"
    assert first["candidate"] and not first["obstacle"]
    assert first["nearest_mm"] == 190
    assert detector.evaluate(reading(distances, statuses, 2))["obstacle"]


def test_confirmed_obstacle_needs_two_distinct_clear_frames_to_release():
    distances, statuses = floor_frame()
    blocked = distances.copy()
    blocked[3 * 8 + 3] = blocked[3 * 8 + 4] = 300
    detector = TofObstacle()
    assert detector.evaluate(reading(blocked, statuses, 1))["candidate"]
    assert detector.evaluate(reading(blocked, statuses, 2))["obstacle"]

    first_clear = detector.evaluate(reading(distances, statuses, 3))
    assert first_clear["state"] == "ready"
    assert first_clear["obstacle"] and first_clear["candidate"]
    assert first_clear["reason"] == "obstacle"
    metrics = {"status": "ok", "best_open": 0.8, "confidence": 0.5,
               "turn_bias": 0.0, "best_zone": "C"}
    assert NavControllerV1(tof_enable=True, escape_enable=False).update(
        metrics, tof=first_clear
    )[0] == 0.0
    assert detector.evaluate(reading(distances, statuses, 3))["obstacle"]

    clear = detector.evaluate(reading(distances, statuses, 4))
    assert clear["reason"] == "clear"
    assert not clear["candidate"] and not clear["obstacle"]
    assert NavControllerV1(tof_enable=True, escape_enable=False).update(
        metrics, tof=clear
    )[0] > 0


def test_invalid_frame_interrupts_obstacle_release_streak():
    distances, statuses = floor_frame()
    blocked = distances.copy()
    blocked[3 * 8 + 3] = blocked[3 * 8 + 4] = 300
    detector = TofObstacle()
    detector.evaluate(reading(blocked, statuses, 1))
    assert detector.evaluate(reading(blocked, statuses, 2))["obstacle"]
    assert detector.evaluate(reading(distances, statuses, 3))["obstacle"]
    assert detector.evaluate(reading([0] * 64, [0] * 64, 4))["state"] == "invalid"
    assert detector.evaluate(reading(distances, statuses, 5))["obstacle"]
    assert detector.evaluate(reading(distances, statuses, 6))["reason"] == "clear"


def test_measured_floor_near_return_without_same_row_reference_is_invalid():
    distances, statuses = measured_floor_frame()
    for col in (0, 1, 6, 7):
        statuses[7 * 8 + col] = 0
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "invalid"
    assert info["reason"] == "unreferenced_near_return"


def test_one_floor_row_with_missing_center_returns_stays_invalid():
    distances, statuses = measured_floor_frame()
    for row in (5, 6):
        for col in (0, 1, 6, 7):
            statuses[row * 8 + col] = 0
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "invalid"
    assert info["reason"] == "insufficient_floor_coverage"


def test_measured_floor_with_too_few_valid_center_returns_stays_invalid():
    distances, statuses = measured_floor_frame()
    for col in (2, 3, 4, 5):
        statuses[6 * 8 + col] = 0
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["center_valid"] == 7
    assert info["state"] == "invalid"
    assert info["reason"] == "insufficient_center_coverage"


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
    statuses = [0 if col in (0, 1, 6, 7) else (5, 6, 9)[row % 3]
                for row in range(8) for col in range(8)]
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "ready"
    assert info["floor_mm"] is None
    assert info["corridor_mm"] == 1150
    assert info["reason"] == "distant_corridor"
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
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "invalid"
    assert info["reason"] == "incomplete_distant_corridor"
    assert info["center_missing"] == 1
    statuses[3 * 8 + 3] = 5
    distances[3 * 8 + 3] = 300
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "invalid"
    assert info["reason"] == "unreferenced_near_return"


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
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "invalid"
    assert info["reason"] == "unreferenced_near_return"
    assert info["floor_rows_valid"] == 7
    assert info["center_near_rows_mask"] & (1 << 7)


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
    assert info["reason"] in (
        "missing_frame", "stale_frame", "insufficient_valid_zones"
    )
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
    assert TofObstacle().evaluate(latest.snapshot())["reason"] == "malformed_frame"


def test_uart_grid_keeps_distance_and_status_at_the_same_row_column():
    distances = [500 + i for i in range(64)]
    statuses = [5 if i in (0, 7, 56, 63) else 9 if i == 7 * 8 + 3 else 0
                for i in range(64)]
    line = "TOF,123," + "".join(f"{d:04X}" for d in distances) + "," + "".join(
        f"{s:02X}" for s in statuses
    )
    _, decoded_distances, decoded_statuses = parse_tof_line(line)
    for row, col in ((0, 0), (0, 7), (7, 0), (7, 7), (7, 3)):
        index = row * 8 + col
        assert decoded_distances[index] == distances[index]
        assert decoded_statuses[index] == statuses[index]


def test_camera_decision_and_turn_still_work():
    frame = np.full((120, 160, 3), (80, 90, 100), dtype=np.uint8)
    metrics = NavDecisionV2().analyze(frame)
    assert metrics["status"] == "ok"
    assert metrics["best_zone"] in ("L", "C", "R")
    assert NavControllerV1(tof_enable=False).update(metrics)[0] > 0
