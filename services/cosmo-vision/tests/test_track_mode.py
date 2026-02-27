from pathlib import Path
from types import SimpleNamespace
import sys
import threading


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosmo_vision.mode_logic import resolve_mode_worker_toggles  # noqa: E402
from cosmo_vision.tracking.track_supervisor import (  # noqa: E402
    TARGET_KIND_OBJECT,
    TrackSupervisor,
)


def _make_supervisor():
    store = SimpleNamespace(
        get_object_detections=lambda: ([], 0.0),
        get_face_detections=lambda: ([], 0.0),
    )
    bus = SimpleNamespace(publish=lambda topic, payload: None)
    return TrackSupervisor(
        store=store,
        bus=bus,
        stop=threading.Event(),
        face_enable=threading.Event(),
        obj_enable=threading.Event(),
        tracker_kind="KCF",
        tracker_reinit_s=1.0,
        track_status_hz=2.0,
        search_timeout_s=5.0,
        track_update_hz=5.0,
        track_status_debug=False,
        track_control_hz=0.0,
        track_v_max=0.2,
        track_w_max=0.8,
        track_center_deadband=0.1,
        track_bbox_h_target=0.3,
        track_ttl_ms=500,
        track_search_w=0.6,
        track_ema_alpha=0.4,
        counters=None,
    )


def _det(label: str, score: float, bbox):
    box = SimpleNamespace(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3])
    return SimpleNamespace(label=label, score=score, box=box)


def test_object_track_mode_disables_face_worker():
    obj_on, face_on, kind = resolve_mode_worker_toggles(
        {"target_kind": "object_label"},
        mode="track",
        enabled=True,
        current_face_on=True,
    )
    assert kind == TARGET_KIND_OBJECT
    assert obj_on is True
    assert face_on is False


def test_object_acquire_prefers_highest_score_with_alias():
    sup = _make_supervisor()
    sup._store = SimpleNamespace(
        get_object_detections=lambda: (
            [
                _det("sports ball", 0.25, (10, 10, 20, 20)),
                _det("sports ball", 0.92, (30, 30, 70, 70)),
                _det("cat", 0.99, (1, 1, 5, 5)),
            ],
            1.0,
        ),
        get_face_detections=lambda: ([], 0.0),
    )
    picked = sup._get_acquire_candidate_bbox(target="ball", target_kind=TARGET_KIND_OBJECT)
    assert picked == (30.0, 30.0, 70.0, 70.0)


def test_object_reacquire_prefers_iou_then_falls_back_to_score():
    sup = _make_supervisor()
    track_bbox = (10.0, 10.0, 20.0, 20.0)

    iou_first = [
        ((0.0, 0.0, 12.0, 12.0), 0.99),
        ((9.0, 9.0, 21.0, 21.0), 0.10),
    ]
    assert sup._select_reacquire_candidate(track_bbox, iou_first, min_iou=0.10) == (9.0, 9.0, 21.0, 21.0)

    no_iou = [
        ((100.0, 100.0, 110.0, 110.0), 0.2),
        ((200.0, 200.0, 220.0, 220.0), 0.8),
    ]
    assert sup._select_reacquire_candidate(track_bbox, no_iou, min_iou=0.10) == (200.0, 200.0, 220.0, 220.0)
