from typing import Any, Dict, Tuple


TRACK_TARGET_KIND_PERSON = "person_name"
TRACK_TARGET_KIND_OBJECT = "object_label"


def resolve_mode_worker_toggles(
    payload: Dict[str, Any],
    *,
    mode: str,
    enabled: bool,
    current_face_on: bool,
) -> Tuple[bool, bool, str]:
    target_kind = str(payload.get("target_kind") or TRACK_TARGET_KIND_PERSON).strip().lower()
    track_on = bool(enabled and (mode == "track"))
    obj_on = bool(payload.get("object_detection", enabled and (mode == "search")))
    if "face_detection" in payload:
        face_on = bool(payload.get("face_detection"))
    else:
        face_on = bool(current_face_on)
    if track_on:
        obj_on = True
        face_on = target_kind != TRACK_TARGET_KIND_OBJECT
    return obj_on, face_on, target_kind

