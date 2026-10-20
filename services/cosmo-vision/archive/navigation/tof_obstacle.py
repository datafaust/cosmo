"""UART ToF frames and conservative floor-relative obstacle detection."""

import statistics
import threading
import time


def parse_tof_line(line):
    """TOF,<ESP32 millis>,<64 uint16 hex distances>,<64 uint8 hex statuses>."""
    parts = line.strip().split(",")
    if len(parts) != 4 or parts[0] != "TOF":
        raise ValueError("bad ToF frame")
    stamp = int(parts[1])
    if stamp < 0 or len(parts[2]) != 256 or len(parts[3]) != 128:
        raise ValueError("bad ToF frame size")
    distances = [int(parts[2][i : i + 4], 16) for i in range(0, 256, 4)]
    statuses = [int(parts[3][i : i + 2], 16) for i in range(0, 128, 2)]
    return stamp, distances, statuses


class LatestTof:
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._received = 0.0
        self._stamp = None

    def update_line(self, line):
        try:
            stamp, distances, statuses = parse_tof_line(line)
        except ValueError:
            self.mark_invalid()
            raise
        with self._lock:
            if stamp != self._stamp:
                self._frame = (distances, statuses)
                self._received = time.monotonic()
                self._stamp = stamp

    def mark_invalid(self):
        with self._lock:
            self._frame = ([], [])
            self._received = time.monotonic()
            self._stamp = None

    def snapshot(self):
        with self._lock:
            frame, received, stamp = self._frame, self._received, self._stamp
        return frame, (time.monotonic() - received) * 1000 if received else None, stamp


class TofObstacle:
    def __init__(
        self,
        max_mm=350,
        floor_margin_mm=80,
        bottom_margin_mm=40,
        min_zones=2,
        confirm_frames=2,
        stale_ms=500,
        min_valid_zones=12,
        min_floor_mm=250,
    ):
        self.max_mm = max_mm
        self.floor_margin_mm = floor_margin_mm
        self.bottom_margin_mm = bottom_margin_mm
        self.min_zones = min_zones
        self.confirm_frames = confirm_frames
        self.stale_ms = stale_ms
        self.min_valid_zones = min_valid_zones
        self.min_floor_mm = min_floor_mm
        self._last_stamp = None
        self._streak = 0
        self._obstacle_latched = False
        self._clear_streak = 0

    def _confirm_clear(self, stamp):
        if stamp != self._last_stamp:
            self._streak = 0
            if self._obstacle_latched:
                self._clear_streak += 1
                if self._clear_streak >= 2:
                    self._obstacle_latched = False
                    self._clear_streak = 0
            self._last_stamp = stamp

    def evaluate(self, snapshot):
        frame, age_ms, stamp = snapshot
        result = {
            "state": "unavailable",
            "reason": "missing_frame",
            "age_ms": age_ms,
            "obstacle": False,
            "candidate": False,
            "nearest_mm": None,
            "corridor_mm": None,
            "floor_mm": None,
            "cluster_zones": 0,
            "valid_zones": 0,
            "center_valid": 0,
            "center_near": 0,
            "center_missing": 32,
            "floor_rows_valid": 0,
            "floor_rows_required": 2,
            "floor_rows_mask": 0,
            "center_near_rows_mask": 0,
            "center_missing_rows_mask": 0,
        }
        if frame is None:
            self._streak = 0
            self._clear_streak = 0
            return result
        if age_ms is None or age_ms > self.stale_ms:
            result["state"] = "stale"
            result["reason"] = "stale_frame"
            self._streak = 0
            self._clear_streak = 0
            return result
        distances, statuses = frame
        if len(distances) != 64 or len(statuses) != 64:
            result["state"] = "invalid"
            result["reason"] = "malformed_frame"
            self._streak = 0
            self._clear_streak = 0
            return result

        def valid(i):
            return statuses[i] in (5, 6, 9) and 30 <= distances[i] <= 4000

        valid_zones = [valid(i) for i in range(64)]
        result["valid_zones"] = sum(valid_zones)
        center = [r * 8 + c for r in range(8) for c in range(2, 6)]
        result["center_valid"] = sum(valid_zones[i] for i in center)
        result["center_missing"] = 32 - result["center_valid"]
        result["center_near"] = sum(
            valid_zones[i] and distances[i] <= self.max_mm for i in center
        )
        for row in range(8):
            if any(valid_zones[row * 8 + col] and distances[row * 8 + col] <= self.max_mm
                   for col in range(2, 6)):
                result["center_near_rows_mask"] |= 1 << row
            if any(not valid_zones[row * 8 + col] for col in range(2, 6)):
                result["center_missing_rows_mask"] |= 1 << row
            if sum(valid_zones[row * 8 + col] for col in (0, 1, 6, 7)) >= 2:
                result["floor_rows_mask"] |= 1 << row
        result["floor_rows_valid"] = sum(
            bool(result["floor_rows_mask"] & (1 << row)) for row in range(8)
        )

        if result["valid_zones"] < self.min_valid_zones:
            result["state"] = "invalid"
            result["reason"] = "insufficient_valid_zones"
            self._streak = 0
            self._clear_streak = 0
            return result
        if result["center_valid"] < 7:
            result["state"] = "invalid"
            result["reason"] = "insufficient_center_coverage"
            self._streak = 0
            self._clear_streak = 0
            return result
        result["corridor_mm"] = min(
            distances[r * 8 + c]
            for r in range(8)
            for c in range(2, 6)
            if valid(r * 8 + c)
        )

        # Compare each central zone with floor on the same row. The bottom row
        # remains eligible; its smaller margin allows a low cube to stand out.
        cells = set()
        floors = []
        row_floors = {}
        unreferenced_near = False
        for row in range(8):
            sides = [
                distances[row * 8 + col] for col in (0, 1, 6, 7) if valid(row * 8 + col)
            ]
            if len(sides) < 2:
                if any(
                    valid(row * 8 + col) and distances[row * 8 + col] <= self.max_mm
                    for col in range(2, 6)
                ):
                    unreferenced_near = True
                continue
            floor = statistics.median(sides)
            # A close object can fill the side zones and masquerade as floor.
            if floor < self.min_floor_mm:
                if any(
                    valid(row * 8 + col) and distances[row * 8 + col] <= self.max_mm
                    for col in range(2, 6)
                ):
                    unreferenced_near = True
                continue
            floors.append(floor)
            row_floors[row] = floor
            for col in range(2, 6):
                i = row * 8 + col
                margin = self.bottom_margin_mm if row == 7 else self.floor_margin_mm
                if (
                    valid(i)
                    and distances[i] <= self.max_mm
                    and distances[i] <= floor - margin
                ):
                    cells.add((row, col))

        result["floor_mm"] = min(floors) if floors else None
        if unreferenced_near:
            result["state"] = "invalid"
            result["reason"] = "unreferenced_near_return"
            self._streak = 0
            self._clear_streak = 0
            return result
        seven_center = result["center_valid"] == 7
        if seven_center:
            # The one missing center return must be in row 6, directly above a
            # complete bottom row. Both rows need independent side references.
            lower_floor = (
                all(valid_zones[7 * 8 + col] for col in range(2, 6))
                and sum(valid_zones[6 * 8 + col] for col in range(2, 6)) == 3
                and 6 in row_floors and 7 in row_floors
                and row_floors[6] > row_floors[7]
                and all(
                    abs(distances[row * 8 + col] - row_floors[row])
                    <= (self.bottom_margin_mm if row == 7 else self.floor_margin_mm)
                    for row in (6, 7) for col in range(2, 6)
                    if valid_zones[row * 8 + col]
                )
                and all(
                    distances[6 * 8 + col] > distances[7 * 8 + col]
                    for col in range(2, 6) if valid_zones[6 * 8 + col]
                )
            )
        else:
            lower_floor = False
        near_cells = bool(cells)
        if len(floors) < result["floor_rows_required"]:
            # Two referenced rows tolerate one missing lower floor row. Without
            # them, only a fully measured distant corridor is clear.
            if all(
                valid(r * 8 + c) and distances[r * 8 + c] > self.max_mm
                for r in range(8)
                for c in range(2, 6)
            ):
                self._confirm_clear(stamp)
                result["state"] = "ready"
                result["obstacle"] = self._obstacle_latched
                result["candidate"] = self._obstacle_latched
                result["reason"] = "obstacle" if self._obstacle_latched else "distant_corridor"
            else:
                result["state"] = "invalid"
                result["reason"] = (
                    "insufficient_floor_coverage" if result["center_near"]
                    else "incomplete_distant_corridor"
                )
                self._streak = 0
                self._clear_streak = 0
            return result

        # Require adjacent zones, with status 6/9 contributing half a zone.
        while cells:
            start = cells.pop()
            cluster = {start}
            pending = [start]
            while pending:
                row, col = pending.pop()
                neighbors = {
                    (row - 1, col),
                    (row + 1, col),
                    (row, col - 1),
                    (row, col + 1),
                } & cells
                cells -= neighbors
                cluster |= neighbors
                pending.extend(neighbors)
            weight = sum(1 if statuses[r * 8 + c] == 5 else 0.5 for r, c in cluster)
            if len(cluster) >= self.min_zones and weight >= self.min_zones - 0.5:
                result["candidate"] = True
                result["cluster_zones"] = max(result["cluster_zones"], len(cluster))
                distance = min(distances[r * 8 + c] for r, c in cluster)
                result["nearest_mm"] = min(result["nearest_mm"] or distance, distance)
        if seven_center and not result["candidate"] and (not lower_floor or near_cells):
            result["state"] = "invalid"
            result["reason"] = "insufficient_center_coverage"
            self._streak = 0
            self._clear_streak = 0
            return result
        if result["candidate"]:
            if stamp != self._last_stamp:
                self._streak += 1
                self._clear_streak = 0
                if self._streak >= self.confirm_frames:
                    self._obstacle_latched = True
                self._last_stamp = stamp
        else:
            self._confirm_clear(stamp)
        result["obstacle"] = self._obstacle_latched
        # The navigation controller gates forward motion on candidate.
        result["candidate"] |= self._obstacle_latched
        result["state"] = "ready"
        result["reason"] = "obstacle" if result["obstacle"] else (
            "obstacle_candidate" if result["candidate"] else (
                "clear_seven_zone_floor" if seven_center else "clear"
            )
        )
        return result
