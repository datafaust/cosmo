import types
from dataclasses import dataclass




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



mock = [
    Detection(
        bounding_box=BoundingBox(
            origin_x=87, origin_y=300, width=839, height=417
        ),
        categories=[Category(score=.88, category_name='person')]
    )
]


for det in mock:
    print(det.categories[0])