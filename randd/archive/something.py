from collections import deque

# Create a ring buffer with a maximum capacity of 3
ring_buffer = deque(maxlen=3)

# Append items
ring_buffer.append('A')
ring_buffer.append('B')
ring_buffer.append('C')

ring_buffer[0]

#print(f"Buffer full: {list(ring_buffer)}")
#print(ring_buffer)
# Output: Buffer full: ['A', 'B', 'C']

# Appending a new item automatically discards the oldest one ('A')
#ring_buffer.append('D')

#print(f"After appending D: {list(ring_buffer)}")
# Output: After appending D: ['B', 'C', 'D']

# Another append discards the next oldest ('B')
#ring_buffer.append('E')

#print(f"After appending E: {list(ring_buffer)}")
# Output: After appending E: ['C', 'D', 'E']



# import cv2
# import mediapipe as mp
# import time
# from dataclasses import dataclass
# import logging
# import platform

# pf = platform.system()

# if pf == "Linux":
#     from picamera2 import Picamera2

# from randd.preview_server import FrameBuffer, start_preview_server

# logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# log = logging.getLogger("vision")


# TARGET_HZ = 5
# period = 1.0 / TARGET_HZ


# CV_SHOW = True
# HTTP_SERVER = False
# model_path = "./models/ssd_mobilenet_v2.tflite"
# #model_path = "./models/efficientdet_lite0.tflite"

# BaseOptions = mp.tasks.BaseOptions
# ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
# VisionRunningMode = mp.tasks.vision.RunningMode

# options = ObjectDetectorOptions(
#     base_options=BaseOptions(model_asset_path=model_path),
#     max_results=3,
#     running_mode=VisionRunningMode.VIDEO,
#     category_allowlist=["person", "cat", "stove", "refrigerator", "oven", "microwave"],
# )

# port = 8000
# host = "0.0.0.0"
# framebuf = FrameBuffer()
# if HTTP_SERVER:
#     start_preview_server(framebuf=framebuf, host=host, port=port)


# @dataclass(frozen=True, slots=True)
# class ObjBBOX:
#     x1: int
#     y1: int
#     x2: int
#     y2: int


# @dataclass(frozen=True, slots=True)
# class CosmoDetection:
#     label: str | None
#     score: float | None
#     box: ObjBBOX


# def draw_labels(frame, frame_dets):
#     for det in frame_dets:
#         cv2.rectangle(frame, (det.box.x1, det.box.y1), (det.box.x2, det.box.y2), (0, 255, 0), 2)
#         cv2.putText(
#             frame,
#             str(det.label),
#             (det.box.x1, det.box.y1),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             1,
#             (0, 0, 0),
#             2,
#             cv2.LINE_AA,
#         )
#     return frame


# def capture_detections(raw_detections, out: list[CosmoDetection]) -> None:
#     out.clear()
#     for det in raw_detections:
#         label = det.categories[0].category_name if det.categories else None
#         score = det.categories[0].score if det.categories else None

#         x1 = det.bounding_box.origin_x
#         y1 = det.bounding_box.origin_y
#         x2 = det.bounding_box.origin_x + det.bounding_box.width
#         y2 = det.bounding_box.origin_y + det.bounding_box.height

#         out.append(
#             CosmoDetection(label=label, score=score, box=ObjBBOX(int(x1), int(y1), int(x2), int(y2)))
#         )


# def make_detections(detector, frame_rgb, frame_ts_ms, enforce_conf_thresh=True, conf_thresh=0.5):
#     try:
#         mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
#         detection_result = detector.detect_for_video(mp_image, frame_ts_ms)
#         dets = detection_result.detections or []
#         if enforce_conf_thresh:
#             dets = [d for d in dets if d.categories and d.categories[0].score >= conf_thresh]
#         return dets
#     except Exception:
#         log.exception("make_detections failed (frame_ts=%s)", frame_ts_ms)
#         return []


# def calculate_frame_ts(start, end):
#     return int((end - start) * 1000)


# def encode_frame(frame_bgr, publish):
#     ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
#     if not ok:
#         log.warning("cv2.imencode failed")
#         return
#     publish(buf.tobytes())

# class Perf:
#     __slots__ = ("log_every", "t0", "t_last", "tick_id",
#                  "acc", "cnt", "win_start")

#     def __init__(self, log_every: int = 30):
#         self.log_every = max(1, int(log_every))
#         self.t0 = 0.0
#         self.t_last = 0.0
#         self.tick_id = 0

#         # accumulated seconds per stage in current window
#         self.acc = {"tick": 0.0, "sleep": 0.0}
#         self.cnt = 0
#         self.win_start = time.perf_counter()

#     def tick_start(self):
#         self.tick_id += 1
#         self.cnt += 1
#         t = time.perf_counter()
#         self.t0 = t
#         self.t_last = t

#     def mark(self, name: str):
#         """Call after finishing a stage to record time since last mark."""
#         t = time.perf_counter()
#         dt = t - self.t_last
#         self.acc[name] = self.acc.get(name, 0.0) + dt
#         self.t_last = t

#     def add_sleep(self, dt_sleep_s: float):
#         if dt_sleep_s > 0:
#             self.acc["sleep"] += dt_sleep_s

#     def tick_end(self):
#         t = time.perf_counter()
#         self.acc["tick"] += (t - self.t0)

#         if self.tick_id % self.log_every != 0:
#             return

#         elapsed = t - self.win_start
#         hz = self.cnt / elapsed if elapsed > 0 else 0.0

#         def ms(x): return 1000.0 * x

#         # pretty-print known stages if present
#         stages = [k for k in self.acc.keys() if k not in ("tick", "sleep")]
#         stage_parts = " ".join([f"{k}={ms(self.acc[k]/self.cnt):.2f}ms" for k in stages])

#         log.info(
#             "perf ticks=%d hz=%.2f | tick=%.2fms sleep=%.2fms %s",
#             self.cnt,
#             hz,
#             ms(self.acc["tick"]/self.cnt),
#             ms(self.acc["sleep"]/self.cnt),
#             stage_parts
#         )

#         # reset window
#         for k in list(self.acc.keys()):
#             self.acc[k] = 0.0
#         self.cnt = 0
#         self.win_start = time.perf_counter()


# def main(detector, cap):
#     frame_detections: list[CosmoDetection] = []
#     t0 = time.monotonic()
#     next_t = time.monotonic()

#     perf = Perf(log_every=30)

#     while True:
#         now = time.monotonic()

#         if now < next_t:
#             dt_sleep = next_t - now
#             perf.add_sleep(dt_sleep)
#             time.sleep(dt_sleep)
#             continue
#         if now - next_t > period:
#             missed = int((now - next_t) // period)
#             next_t += missed * period

#         # Schedule the next tick
#         next_t += period
#         perf.tick_start()

#         # now we do our work ------

#         if pf == "Linux":
#             frame = cap.capture_array()

#         else:
#             ok, frame = cap.read()
#             if not ok:
#                 break
#         perf.mark("capture")
        
#         # create frame_timestamp
#         t_capture = time.monotonic()
#         frame_timestamp_ms = calculate_frame_ts(t0, t_capture)

#         # convert to RGB for the detector
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         perf.mark("cvt_color")

#         raw_detections = make_detections(detector, frame_rgb, frame_timestamp_ms)
#         perf.mark("detect")

#         capture_detections(raw_detections, frame_detections)
#         perf.mark("capture_dets")

#         # --- overlay / encode decision ---
#         encode_needed = HTTP_SERVER and framebuf.should_encode(2.0)
#         need_overlay = CV_SHOW or encode_needed

#         if need_overlay:
#             draw_labels(frame, frame_detections)

#         if encode_needed:

#             preview = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

#             encode_frame(preview, framebuf.update)

#         if CV_SHOW:
#             cv2.imshow("frame", frame)
#             if cv2.waitKey(1) == 27:
#                 break
#         perf.tick_end()

# if __name__ == "__main__":
#     with mp.tasks.vision.ObjectDetector.create_from_options(options) as detector:
#         if pf == "Linux":
#             cap = Picamera2()
#             cap.configure(cap.create_preview_configuration(main={"size": (640, 480), "format": "BGR888"}))
#             cap.start()
#         else:
#             cap = cv2.VideoCapture(0)

#         try:
#             main(detector, cap)
#         finally:
#             # Picamera2 doesn't have release(); guard cleanup
#             try:
#                 if pf == "Linux":
#                     cap.stop()
#                     cap.close()
#                 else:
#                     cap.release()
#             except Exception:
#                 pass
#             cv2.destroyAllWindows()




        
        