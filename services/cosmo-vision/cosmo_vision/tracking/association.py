"""
Association helpers for matching face bboxes to person bboxes.

BBox format: (x1, y1, x2, y2) in absolute pixel coordinates.
If you have (x, y, w, h), use xywh_to_xyxy().
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

from ..utilities import BBox, bbox_area, bbox_iou


def xywh_to_xyxy(b: Sequence[float]) -> BBox:
    x, y, w, h = b
    return (float(x), float(y), float(x + w), float(y + h))


def xyxy_to_xywh(b: Sequence[float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = b
    return (float(x1), float(y1), float(x2 - x1), float(y2 - y1))


def contains_point(b: BBox, x: float, y: float) -> bool:
    x1, y1, x2, y2 = b
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def center(b: BBox) -> Tuple[float, float]:
    x1, y1, x2, y2 = b
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def select_person_bbox_for_face(
    face_bbox: BBox,
    person_bboxes: Iterable[BBox],
    *,
    iou_threshold: float = 0.10,
) -> Optional[BBox]:
    """
    Select the best person bbox for a given face bbox.

    Strategy:
    1) If any person bbox contains the face center, return the smallest-area bbox.
       (This favors tighter person boxes when face is clearly inside.)
    2) Else choose the person bbox with max IoU to face bbox if IoU >= threshold.
    3) Else return None.
    """
    person_list = list(person_bboxes)
    if not person_list:
        return None

    cx, cy = center(face_bbox)
    contained = [b for b in person_list if contains_point(b, cx, cy)]
    if contained:
        return min(contained, key=bbox_area)

    best_bbox: Optional[BBox] = None
    best_iou = 0.0
    for b in person_list:
        s = bbox_iou(face_bbox, b)
        if s > best_iou:
            best_iou = s
            best_bbox = b

    if best_bbox is not None and best_iou >= float(iou_threshold):
        return best_bbox
    return None
