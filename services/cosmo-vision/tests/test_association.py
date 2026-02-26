from cosmo_vision.tracking.association import select_person_bbox_for_face, xywh_to_xyxy
from cosmo_vision.utilities import bbox_iou


def test_contains_center_prefers_smallest_area():
    face = (10, 10, 20, 20)
    person_big = (0, 0, 40, 40)
    person_small = (8, 8, 22, 22)
    assert select_person_bbox_for_face(face, [person_big, person_small]) == person_small


def test_iou_tie_breaks_on_max_iou():
    face = (10, 10, 20, 20)
    # No containment of center point (face center at 15,15)
    p1 = (0, 0, 14, 14)   # small overlap
    p2 = (12, 12, 26, 26) # larger overlap
    assert select_person_bbox_for_face(face, [p1, p2], iou_threshold=0.01) == p2
    assert bbox_iou(face, p2) > bbox_iou(face, p1)


def test_iou_threshold_no_match():
    face = (10, 10, 20, 20)
    p1 = (0, 0, 5, 5)
    p2 = (30, 30, 40, 40)
    assert select_person_bbox_for_face(face, [p1, p2], iou_threshold=0.1) is None


def test_xywh_conversion():
    assert xywh_to_xyxy((1, 2, 3, 4)) == (1.0, 2.0, 4.0, 6.0)
