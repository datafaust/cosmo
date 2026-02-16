from randd.vision_refactor_2 import ObjBBOX, calculate_frame_ts, capture_detections, CosmoDetection, make_detections, draw_labels
from dataclasses import dataclass
import numpy as np
import pytest

# data classes for mocks
@dataclass
class BoundingBox:
    origin_x : int
    origin_y : int
    width : int
    height : int

@dataclass
class Category:
    score: float
    category_name : str

@dataclass
class Detection:
    bounding_box: BoundingBox
    categories: Category

@dataclass
class DetectionResult:
    detections : Detection

detection_sample = [
        Detection(
            bounding_box=BoundingBox(
                origin_x=87, origin_y=300, width=839, height=417
            ),
            categories=[Category(score=.88, category_name='person')]
        )
    ]
        

class FakeDetector:
    def __init__(self):
        pass

    def detect_for_video(self):
        return DetectionResult(detections=detection_sample)


def test_calculate_frame_ts():
    start = 1000
    end = 1002
    out = calculate_frame_ts(start, end)
    assert out == 2000
    assert isinstance(out, int) 

def test_capture_detections():
    mock = detection_sample
    frame_detections = []
    #out = capture_detections(mock)
    #expected = CosmoDetection(label='person', score = 0.88, box=ObjBBOX(x1=87, y1=300, x2=(87+839), y2=(300 + 417)))
    #assert out[0] == expected
    try:
        capture_detections(mock, frame_detections)
    except Exception as e:
        pytest.fail(f"capturing detections failed: {e}")
    
def test_make_detections():
    frame = np.zeros((2,2,3), dtype=np.uint8)
    detector = FakeDetector()
    out = make_detections(detector=detector, frame = frame, frame_ts=1351)
    # detections will not work should return empty list
    assert out ==  []
    

def test_draw_labels():
    frame_detections = [CosmoDetection(label='person', score = 0.88, box=ObjBBOX(x1=87, y1=300, x2=(87+839), y2=(300 + 417)))]
    frame = np.zeros((2,2,3), dtype=np.uint8)
    
    try:
        draw_labels(frame, frame_detections)
    except Exception as e:
        pytest.fail(f"pytest draw lables through error {e}")



