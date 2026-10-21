import csv
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "archive" / "navigation"))

from nav_controller_v1 import NavControllerV1  # noqa: E402
from nav_decision_v2 import NavDecisionV2  # noqa: E402
import navigation_prototype as nav  # noqa: E402
import capture_tof_frames  # noqa: E402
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


def seven_zone_floor_frame():
    distances = [1150] * 64
    statuses = [0] * 64
    for row, floor in ((6, 400), (7, 300)):
        for col in range(8):
            distances[row * 8 + col] = floor
            statuses[row * 8 + col] = 5
    statuses[6 * 8 + 3] = 255
    return distances, statuses


@pytest.mark.parametrize("missing_col", range(2, 6))
def test_seven_zone_floor_dropout_and_eight_zone_boundary(missing_col):
    distances, statuses = seven_zone_floor_frame()
    statuses[6 * 8 + 3] = 5
    statuses[6 * 8 + missing_col] = 255
    detector = TofObstacle()
    seven = detector.evaluate(reading(distances, statuses, 1))
    assert (seven["state"], seven["reason"], seven["center_valid"]) == (
        "ready", "clear_seven_zone_floor", 7
    )
    assert not seven["candidate"] and not seven["obstacle"]
    assert NavControllerV1(tof_enable=True).update(drive_metrics(), tof=seven)[0] > 0
    statuses[6 * 8 + missing_col] = 5
    eight = detector.evaluate(reading(distances, statuses, 2))
    assert (eight["state"], eight["reason"], eight["center_valid"]) == (
        "ready", "clear", 8
    )


@pytest.mark.parametrize("change", [
    lambda d, s: s.__setitem__(6 * 8 + 2, 255),  # fewer than seven
    lambda d, s: (s.__setitem__(7 * 8 + 2, 255), s.__setitem__(6 * 8 + 3, 5)),
    lambda d, s: (s.__setitem__(6 * 8 + 2, 255), s.__setitem__(5 * 8 + 2, 5)),
    lambda d, s: [s.__setitem__(6 * 8 + col, 0) for col in (0, 1, 6)],
    lambda d, s: [s.__setitem__(7 * 8 + col, 0) for col in (0, 1, 6)],
    lambda d, s: d.__setitem__(7 * 8 + 2, 390),  # not floor-like
    lambda d, s: d.__setitem__(6 * 8 + 2, 300),  # reversed row gradient
    lambda d, s: d.__setitem__(7 * 8 + 2, 245),  # isolated near evidence
])
def test_seven_zone_exception_rejects_missing_or_inconsistent_floor(change):
    distances, statuses = seven_zone_floor_frame()
    change(distances, statuses)
    info = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert info["state"] == "invalid"
    assert not info["candidate"]
    assert NavControllerV1(tof_enable=True).update(drive_metrics(), tof=info)[0] == 0


def test_seven_zone_bottom_obstacle_and_unreferenced_near_remain_blocked():
    distances, statuses = seven_zone_floor_frame()
    distances[7 * 8 + 3] = distances[7 * 8 + 4] = 190
    candidate = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert candidate["state"] == "ready"
    assert candidate["reason"] == "obstacle_candidate"
    assert candidate["candidate"]
    assert NavControllerV1(tof_enable=True).update(drive_metrics(), tof=candidate)[0] == 0

    distances, statuses = seven_zone_floor_frame()
    distances[5 * 8 + 3] = 180
    statuses[5 * 8 + 3] = 5
    statuses[6 * 8 + 2] = 255  # four in row 7, two in row 6, one in row 5
    unreferenced = TofObstacle().evaluate(reading(distances, statuses, 1))
    assert unreferenced["reason"] == "unreferenced_near_return"
    assert unreferenced["state"] == "invalid"


def test_broad_obstacle_matching_side_returns_remains_known_limitation():
    # A broad object at 300 mm can still supply its own apparent floor reference.
    distances = [300] * 64
    info = TofObstacle().evaluate(reading(distances, [5] * 64, 1))
    assert info["center_valid"] == 32
    assert info["state"] == "ready" and info["reason"] == "clear"


@pytest.mark.parametrize("snapshot", [
    (None, None, None),
    (([0] * 64, [0] * 64), 501, 1),
    (([], []), 0, 1),
])
def test_seven_zone_exception_never_applies_to_unusable_frames(snapshot):
    assert TofObstacle().evaluate(snapshot)["state"] != "ready"


def test_seven_zone_acceptance_appears_in_existing_diagnostic_reason(tmp_path):
    path = tmp_path / "seven.csv"
    csv_file, writer = nav.ensure_csv(str(path), "overwrite", nav.TofCoverageDiagnostics.FIELDS)
    diagnostics = nav.TofCoverageDiagnostics(writer, csv_file, sample_limit=1)
    distances, statuses = seven_zone_floor_frame()
    snapshot = reading(distances, statuses, 1)
    diagnostics.observe(snapshot, TofObstacle().evaluate(snapshot), 0.14, 0.0, "drive")
    csv_file.close()
    with path.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["event"] == "sample"
    assert row["center_valid"] == "7"
    assert row["tof_reason"] == "clear_seven_zone_floor"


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


def test_coverage_diagnostics_capture_before_invalid_and_recovery(tmp_path):
    path = tmp_path / "tof_events.csv"
    csv_file, writer = nav.ensure_csv(str(path), "overwrite", nav.TofCoverageDiagnostics.FIELDS)
    diagnostic = nav.TofCoverageDiagnostics(writer, csv_file)
    detector = TofObstacle()
    controller = NavControllerV1(tof_enable=True, escape_enable=False)
    distances, statuses = floor_frame()

    def observe(stamp, distances, statuses):
        snapshot = reading(distances, statuses, stamp)
        info = detector.evaluate(snapshot)
        throttle, turn, ctrl = controller.update(drive_metrics(), tof=info)
        diagnostic.observe(snapshot, info, throttle, turn, ctrl["mode"])
        return info, throttle, turn

    clear_info, clear_t, _ = observe(1, distances, statuses)
    invalid_distances, invalid_statuses = distances.copy(), statuses.copy()
    center = [row * 8 + col for row in range(8) for col in range(2, 6)]
    for index in center[7:]:
        invalid_statuses[index] = 0
    invalid_statuses[center[7]] = 5
    invalid_distances[center[7]] = 5000
    invalid_statuses[center[8]] = 9
    invalid_distances[center[8]] = 20
    invalid_info, invalid_t, invalid_r = observe(2, invalid_distances, invalid_statuses)
    diagnostic.uart_sent(b"DRV,0.00,0.00\n")
    observe(2, invalid_distances, invalid_statuses)
    observe(3, invalid_distances, invalid_statuses)
    recovered_info, recovered_t, _ = observe(4, distances, statuses)
    diagnostic.uart_sent(b"DRV,0.14,0.00\n")
    csv_file.close()

    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["event"] for row in rows] == [
        "before", "coverage_invalid", "uart_sent", "recovered", "uart_sent"
    ]
    before, invalid, invalid_uart, recovered, recovered_uart = rows
    assert [row["stamp"] for row in (before, invalid, recovered)] == ["1", "2", "4"]
    assert all(row["mono_ms"] and row["observed_unix_ms"] for row in rows)
    assert invalid["tof_reason"] == "insufficient_center_coverage"
    assert invalid["valid_zones"] == str(invalid_info["valid_zones"])
    assert invalid["center_valid"] == str(invalid_info["center_valid"]) == "7"
    assert [float(invalid["cmd_t"]), float(invalid["cmd_r"])] == [invalid_t, invalid_r] == [0.0, 0.0]
    assert clear_info["state"] == recovered_info["state"] == "ready"
    assert clear_t == recovered_t == controller.base_fwd
    assert json.loads(before["distances_mm"]) == distances
    assert json.loads(before["statuses"]) == statuses
    assert json.loads(invalid["distances_mm"]) == invalid_distances
    assert json.loads(invalid["statuses"]) == invalid_statuses
    assert json.loads(recovered["distances_mm"]) == distances
    assert json.loads(recovered["statuses"]) == statuses
    valid = json.loads(invalid["valid"])
    assert len(valid) == 64
    assert valid[center[7]] == valid[center[8]] == valid[center[9]] == 0
    assert invalid["floor_reference_mask"] == str(255)
    assert invalid["floor_rows_mask"] == str(invalid_info["floor_rows_mask"])
    assert invalid_uart["uart_command"] == "DRV,0.00,0.00"
    assert invalid_uart["distances_mm"] == invalid_uart["statuses"] == ""
    assert recovered_uart["uart_command"] == "DRV,0.14,0.00"
    assert recovered["center_valid"] == "32"


def test_diagnostics_sample_limit_and_raw_frame_round_trip(tmp_path):
    path = tmp_path / "samples.csv"
    csv_file, writer = nav.ensure_csv(str(path), "overwrite", nav.TofCoverageDiagnostics.FIELDS)
    diagnostics = nav.TofCoverageDiagnostics(writer, csv_file, sample_limit=2)
    detector = TofObstacle()
    distances = [30 + index * 61 for index in range(64)]
    statuses = [(5, 6, 9, 0, 255)[index % 5] for index in range(64)]
    originals = []
    for stamp in (1, 1, 2, 3):
        snapshot = reading(distances.copy(), statuses.copy(), stamp)
        info = detector.evaluate(snapshot)
        diagnostics.observe(snapshot, info, 0.0, 0.0, "drive")
        if stamp in (1, 2) and len(originals) < stamp:
            originals.append((snapshot, info["reason"]))
    csv_file.close()

    with path.open(newline="") as handle:
        samples = [row for row in csv.DictReader(handle) if row["event"] == "sample"]
    assert [row["stamp"] for row in samples] == ["1", "2"]
    for row, (original, reason) in zip(samples, originals):
        restored = (json.loads(row["distances_mm"]), json.loads(row["statuses"]))
        assert restored == original[0]
        assert len(restored[0]) == len(restored[1]) == 64
        assert json.loads(row["valid"]) == [
            int(status in (5, 6, 9) and 30 <= distance <= 4000)
            for distance, status in zip(*restored)
        ]
        assert row["tof_reason"] == reason
        replay = TofObstacle().evaluate((restored, 0, int(row["stamp"])))
        assert replay["reason"] == reason


def test_stationary_capture_is_bounded_and_never_writes_uart(tmp_path, monkeypatch):
    distances, statuses = floor_frame()
    line = ("TOF,123," + "".join(f"{distance:04X}" for distance in distances)
            + "," + "".join(f"{status:02X}" for status in statuses) + "\n").encode()

    class ReadOnlyPort:
        def __init__(self, *args, **kwargs):
            self.lines = iter((line, line.replace(b"TOF,123,", b"TOF,124,")))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def readline(self):
            return next(self.lines)

        def write(self, command):
            raise AssertionError("stationary capture must not write UART")

    path = tmp_path / "stationary.csv"
    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=ReadOnlyPort))
    monkeypatch.setattr(sys, "argv", ["capture_tof_frames.py", "--tof-diag-csv",
                                    str(path), "--samples", "2"])
    capture_tof_frames.main()
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["stamp"] for row in rows if row["event"] == "sample"] == ["123", "124"]
    assert all(row["mode"] == "stationary" for row in rows)


def test_coverage_recovery_before_uart_send_does_not_claim_a_stop(tmp_path):
    path = tmp_path / "tof_events.csv"
    csv_file, writer = nav.ensure_csv(str(path), "overwrite", nav.TofCoverageDiagnostics.FIELDS)
    diagnostic = nav.TofCoverageDiagnostics(writer, csv_file)
    detector = TofObstacle()
    distances, statuses = floor_frame()
    first = reading(distances, statuses, 1)
    diagnostic.observe(first, detector.evaluate(first), 0.14, 0.0, "drive")

    invalid_statuses = statuses.copy()
    for row in range(8):
        for col in range(2, 6):
            invalid_statuses[row * 8 + col] = 0
    invalid = reading(distances, invalid_statuses, 2)
    diagnostic.observe(invalid, detector.evaluate(invalid), 0.0, 0.0, "drive")
    recovered = reading(distances, statuses, 3)
    diagnostic.observe(recovered, detector.evaluate(recovered), 0.14, 0.0, "drive")
    diagnostic.uart_sent(b"DRV,0.14,0.00\n")
    csv_file.close()

    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["event"] for row in rows] == [
        "before", "coverage_invalid", "recovered", "uart_sent"
    ]
    assert rows[-1]["tof_reason"] == "clear"
    assert rows[-1]["uart_command"] == "DRV,0.14,0.00"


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


def drive_metrics():
    return {"status": "ok", "best_open": 0.8, "confidence": 0.5,
            "turn_bias": 0.0, "best_zone": "C"}


def near_return_info(distance=150, max_mm=350):
    distances = [distance + 5 if col in (0, 1, 6, 7) else distance
                 for row in range(8) for col in range(8)]
    return TofObstacle(max_mm=max_mm).evaluate(reading(distances, [5] * 64, 1))


def timed_controller(**kwargs):
    controller = NavControllerV1(tof_enable=True, escape_enable=True, **kwargs)
    clock = [0.0]
    controller._now = lambda: clock[0]
    return controller, clock


@pytest.mark.parametrize("turn_dir, best_zone, expected_turn", [
    ("left", "C", -0.60), ("right", "C", 0.60),
    ("auto", "L", 0.60), ("auto", "R", -0.60),
])
@pytest.mark.parametrize("finish_tof, expected_throttle", [
    ({"state": "invalid", "reason": "malformed_frame"}, 0.0),
    ({"state": "ready", "candidate": False}, 0.14),
])
def test_escape_phase_deadlines_match_commands(
    turn_dir, best_zone, expected_turn, finish_tof, expected_throttle
):
    controller, clock = timed_controller(
        escape_back_t=-0.25, escape_back_s=0.40,
        escape_turn=0.60, escape_turn_s=0.40, escape_turn_dir=turn_dir,
    )
    obstacle = {"state": "ready", "candidate": True, "obstacle": True}

    def command_at(at, tof):
        clock[0] = at
        throttle, turn, info = controller.update(
            {**drive_metrics(), "best_zone": best_zone}, tof=tof
        )
        assert (info["cmd_t"], info["cmd_r"]) == (throttle, turn)
        return throttle, turn, info["mode"]

    assert command_at(0.0, obstacle) == (-0.25, 0.0, "escape_back")
    assert command_at(0.39, finish_tof) == (-0.25, 0.0, "escape_back")
    assert command_at(0.40, finish_tof) == (0.0, expected_turn, "escape_turn")
    assert command_at(0.79, finish_tof) == (0.0, expected_turn, "escape_turn")
    assert command_at(0.80, finish_tof) == (expected_throttle, 0.0, "drive")


def test_unreferenced_near_return_waits_then_enters_existing_escape():
    controller, clock = timed_controller()
    near = near_return_info()
    assert near["state"] == "invalid"
    assert near["reason"] == "unreferenced_near_return"
    assert near["center_near"] > 0 and near["corridor_mm"] <= 350

    for at in (0.0, 0.49):
        clock[0] = at
        throttle, turn, info = controller.update(drive_metrics(), tof=near)
        assert (throttle, turn, info["mode"], info["reason"]) == (
            0.0, 0.0, "drive", "tof_unavailable"
        )

    clock[0] = 0.51
    throttle, turn, info = controller.update(drive_metrics(), tof=near)
    assert (throttle, turn, info["mode"], info["reason"]) == (
        controller.escape_back_t, 0.0, "escape_back", "tof_unreferenced_near_escape"
    )
    clock[0] = 0.6
    throttle, _, info = controller.update(drive_metrics(), tof=near)
    assert throttle == controller.escape_back_t
    assert info["reason"] == "tof_unreferenced_near_escape"
    clock[0] = 0.87
    controller.update(drive_metrics(), tof=near)
    clock[0] = 0.88
    throttle, turn, info = controller.update(drive_metrics(), tof=near)
    assert throttle == 0.0 and turn == controller._escape_dir * controller.escape_turn
    assert info["mode"] == "escape_turn"
    assert info["reason"] == "tof_unreferenced_near_escape"


@pytest.mark.parametrize("interrupt", [
    {"state": "ready", "reason": "clear", "candidate": False},
    {"state": "invalid", "reason": "incomplete_distant_corridor"},
    {"state": "invalid", "reason": "insufficient_valid_zones"},
])
def test_unreferenced_near_return_persistence_resets(interrupt):
    controller, clock = timed_controller()
    near = near_return_info()
    controller.update(drive_metrics(), tof=near)
    clock[0] = 0.3
    controller.update(drive_metrics(), tof=interrupt)
    clock[0] = 0.6
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "drive"
    clock[0] = 1.09
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "drive"
    clock[0] = 1.11
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "escape_back"


@pytest.mark.parametrize("tof", [
    None,
    {"state": "unavailable", "reason": "missing_frame"},
    {"state": "stale", "reason": "stale_frame"},
    {"state": "invalid", "reason": "malformed_frame"},
    {"state": "invalid", "reason": "unreferenced_near_return", "center_near": 1},
    {"state": "invalid", "reason": "unreferenced_near_return",
     "center_near": 0, "corridor_mm": 100},
    {"state": "invalid", "reason": "unreferenced_near_return",
     "center_near": 1, "corridor_mm": 400},
    {"state": "invalid", "reason": "incomplete_distant_corridor",
     "center_near": 1, "corridor_mm": 100},
    {"state": "invalid", "reason": "insufficient_valid_zones",
     "center_near": 1, "corridor_mm": 100},
    {"state": "invalid", "reason": "insufficient_center_coverage",
     "center_near": 1, "corridor_mm": 100},
])
def test_other_tof_conditions_remain_stopped_without_escape(tof):
    controller, clock = timed_controller()
    for at in (0.0, 0.6, 1.2):
        clock[0] = at
        throttle, turn, info = controller.update(drive_metrics(), tof=tof)
        assert throttle == turn == 0.0
        assert info["mode"] == "drive"


def test_unreferenced_near_escape_requires_both_feature_flags_and_forward_intent():
    near = near_return_info()
    for options in ({"escape_enable": False, "tof_enable": True},
                    {"escape_enable": True, "tof_enable": False}):
        controller = NavControllerV1(**options)
        controller._now = lambda: 1.0
        controller.update(drive_metrics(), tof=near)
        throttle, _, info = controller.update(drive_metrics(), tof=near)
        assert info["mode"] == "drive"
        assert throttle == (0.0 if options["tof_enable"] else controller.base_fwd)

    controller, clock = timed_controller()
    blocked = {**drive_metrics(), "best_open": 0.0}
    controller.update(blocked, tof=near)
    clock[0] = 1.0
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "drive"


def test_unreferenced_near_escape_uses_configured_max_distance():
    controller, clock = timed_controller(tof_max_mm=100)
    near = near_return_info(distance=150)
    controller.update(drive_metrics(), tof=near)
    clock[0] = 0.6
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "drive"


def test_unreferenced_near_escape_respects_tof_cooldown():
    controller, clock = timed_controller(tof_escape_cooldown_ms=2000)
    near = near_return_info()
    controller.update(drive_metrics(), tof=near)
    clock[0] = 0.51
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "escape_back"
    clock[0] = 0.87
    controller.update(drive_metrics(), tof=near)
    clock[0] = 1.33
    controller.update(drive_metrics(), tof=near)
    clock[0] = 1.34
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "drive"
    clock[0] = 1.9
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "drive"
    clock[0] = 2.52
    assert controller.update(drive_metrics(), tof=near)[2]["mode"] == "escape_back"


def test_existing_confirmed_obstacle_and_camera_escape_still_enter():
    obstacle = {"state": "ready", "candidate": True, "obstacle": True}
    controller, _ = timed_controller()
    assert controller.update(drive_metrics(), tof=obstacle)[2]["reason"] == (
        "enter_escape_tof"
    )
    camera_controller, _ = timed_controller(blocked_streak_n=1)
    blocked = {**drive_metrics(), "status": "blocked"}
    assert camera_controller.update(blocked)[2]["reason"] == "enter_escape_vision"
