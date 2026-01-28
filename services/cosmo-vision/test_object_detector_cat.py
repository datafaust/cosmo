#!/usr/bin/env python3
import io
import sys
import requests
import numpy as np
from PIL import Image

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL = "models/efficientdet_lite0_int8.tflite"
SNAPSHOT_URL = "http://127.0.0.1:8080/snapshot.jpg"  # your preview server if running

def main():
    # Grab one image (either from your preview snapshot endpoint or a file)
    if len(sys.argv) > 1:
        img = Image.open(sys.argv[1]).convert("RGB")
    else:
        r = requests.get(SNAPSHOT_URL, timeout=1.0)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")

    frame_rgb = np.array(img)

    base_options = python.BaseOptions(model_asset_path=MODEL)
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        max_results=5,
        score_threshold=0.4,
    )

    detector = vision.ObjectDetector.create_from_options(options)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = detector.detect(mp_image)

    found = []
    for det in result.detections:
        for cat in det.categories:
            found.append((cat.category_name, cat.score))
    found.sort(key=lambda x: x[1], reverse=True)

    print("Top detections:")
    for name, score in found[:10]:
        print(f"  {name:15s} {score:.2f}")

if __name__ == "__main__":
    main()
