import cv2
import mediapipe as mp
import time
from dataclasses import dataclass
import logging
import platform

pf = platform.system()

if pf == "Linux":
    from picamera2 import Picamera2

from randd.preview_server import FrameBuffer, start_preview_server

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vision")

CV_SHOW = False
HTTP_SERVER = False
DETECT_EVERY_N = 3
LOG_EVERY_N = 30  # <-- perf summary cadence (keep >= 20 to reduce logging overhead)

model_path = "./models/ssd_mobilenet_v2.tflite"
#model_path = "./models/efficientdet_lite0.tflite"

BaseOptions = mp.tasks.BaseOptions
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    max_results=3,
    running_mode=VisionRunningMode.VIDEO,
    category_allowlist=["person", "cat", "stove", "refrigerator", "oven", "microwave"],
)

port = 8000
host = "0.0.0.0"
framebuf = FrameBuffer()
if HTTP_SERVER:
    start_preview_server(framebuf=framebuf, host=host, port=port)


@dataclass(frozen=True, slots=True)
class ObjBBOX:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True, slots=True)
class CosmoDetection:
    label: str | None
    score: float | None
    box: ObjBBOX


def draw_labels(frame, frame_dets):
    for det in frame_dets:
        cv2.rectangle(frame, (det.box.x1, det.box.y1), (det.box.x2, det.box.y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            str(det.label),
            (det.box.x1, det.box.y1),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return frame


def capture_detections(raw_detections, out: list[CosmoDetection]) -> None:
    out.clear()
    for det in raw_detections:
        label = det.categories[0].category_name if det.categories else None
        score = det.categories[0].score if det.categories else None

        x1 = det.bounding_box.origin_x
        y1 = det.bounding_box.origin_y
        x2 = det.bounding_box.origin_x + det.bounding_box.width
        y2 = det.bounding_box.origin_y + det.bounding_box.height

        out.append(
            CosmoDetection(label=label, score=score, box=ObjBBOX(int(x1), int(y1), int(x2), int(y2)))
        )


def make_detections(detector, frame_rgb, frame_ts_ms, enforce_conf_thresh=True, conf_thresh=0.5):
    try:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = detector.detect_for_video(mp_image, frame_ts_ms)
        dets = detection_result.detections or []
        if enforce_conf_thresh:
            dets = [d for d in dets if d.categories and d.categories[0].score >= conf_thresh]
        return dets
    except Exception:
        log.exception("make_detections failed (frame_ts=%s)", frame_ts_ms)
        return []


def calculate_frame_ts(start, end):
    return int((end - start) * 1000)


def encode_frame(frame_bgr, publish):
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        log.warning("cv2.imencode failed")
        return
    publish(buf.tobytes())


class Perf:
    __slots__ = ("tot", "n_frames", "n_detect", "n_encode", "t_start")

    def __init__(self):
        self.tot = {
            "loop": 0.0,
            "capture": 0.0,
            "cvt_rgb": 0.0,
            "detect": 0.0,
            "overlay": 0.0,
            "resize": 0.0,
            "encode": 0.0,
        }
        self.n_frames = 0
        self.n_detect = 0
        self.n_encode = 0
        self.t_start = time.perf_counter()

    def add(self, k, dt_s):
        self.tot[k] += dt_s

    def maybe_log(self, frame_id):
        if frame_id % LOG_EVERY_N != 0:
            return

        elapsed = time.perf_counter() - self.t_start
        fps = self.n_frames / elapsed if elapsed > 0 else 0.0

        def ms(x):  # seconds -> milliseconds
            return 1000.0 * x

        avg_loop = ms(self.tot["loop"] / max(1, self.n_frames))
        avg_cap = ms(self.tot["capture"] / max(1, self.n_frames))
        avg_overlay = ms(self.tot["overlay"] / max(1, self.n_frames))

        avg_cvt = ms(self.tot["cvt_rgb"] / max(1, self.n_detect)) if self.n_detect else 0.0
        avg_det = ms(self.tot["detect"] / max(1, self.n_detect)) if self.n_detect else 0.0

        avg_resize = ms(self.tot["resize"] / max(1, self.n_encode)) if self.n_encode else 0.0
        avg_enc = ms(self.tot["encode"] / max(1, self.n_encode)) if self.n_encode else 0.0

        log.info(
            "perf @frame=%d fps=%.1f | loop=%.2fms cap=%.2fms "
            "| det[n=%d]=cvt=%.2fms infer=%.2fms "
            "| enc[n=%d]=resize=%.2fms jpg=%.2fms "
            "| overlay=%.2fms",
            frame_id,
            fps,
            avg_loop,
            avg_cap,
            self.n_detect,
            avg_cvt,
            avg_det,
            self.n_encode,
            avg_resize,
            avg_enc,
            avg_overlay,
        )

        # reset window
        for k in self.tot:
            self.tot[k] = 0.0
        self.n_frames = 0
        self.n_detect = 0
        self.n_encode = 0
        self.t_start = time.perf_counter()


def main(detector, cap):
    t0 = time.monotonic()
    frame_id = 0
    frame_detections: list[CosmoDetection] = []
    perf = Perf()

    while True:
        t_loop0 = time.perf_counter()

        # --- capture ---
        t_cap0 = time.perf_counter()
        if pf == "Linux":
            frame = cap.capture_array()
            # normalize to BGR for the rest of the pipeline
            #if raw.ndim == 3 and raw.shape[2] == 4:
            #    frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
            #else:
            #    frame = raw
        else:
            ok, frame = cap.read()
            if not ok:
                break
        perf.add("capture", time.perf_counter() - t_cap0)

        frame_id += 1
        t_capture = time.monotonic()
        frame_timestamp_ms = calculate_frame_ts(t0, t_capture)

        # --- detection (every N frames) ---
        detect = (frame_id % DETECT_EVERY_N == 0)
        if detect:
            perf.n_detect += 1

            t_cvt0 = time.perf_counter()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            perf.add("cvt_rgb", time.perf_counter() - t_cvt0)

            t_det0 = time.perf_counter()
            raw_detections = make_detections(detector, frame_rgb, frame_timestamp_ms)
            capture_detections(raw_detections, frame_detections)
            perf.add("detect", time.perf_counter() - t_det0)

        # --- overlay / encode decision ---
        encode_needed = HTTP_SERVER and framebuf.should_encode(2.0)
        need_overlay = CV_SHOW or encode_needed

        if need_overlay:
            t_ov0 = time.perf_counter()
            draw_labels(frame, frame_detections)
            perf.add("overlay", time.perf_counter() - t_ov0)

        if encode_needed:
            perf.n_encode += 1

            t_rs0 = time.perf_counter()
            preview = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            perf.add("resize", time.perf_counter() - t_rs0)

            t_enc0 = time.perf_counter()
            encode_frame(preview, framebuf.update)
            perf.add("encode", time.perf_counter() - t_enc0)

        if CV_SHOW:
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) == 27:
                break

        # --- loop total ---
        perf.n_frames += 1
        perf.add("loop", time.perf_counter() - t_loop0)
        perf.maybe_log(frame_id)


if __name__ == "__main__":
    with mp.tasks.vision.ObjectDetector.create_from_options(options) as detector:
        if pf == "Linux":
            cap = Picamera2()
            cap.configure(cap.create_preview_configuration(main={"size": (640, 480), "format": "BGR888"}))
            cap.start()
        else:
            cap = cv2.VideoCapture(0)

        try:
            main(detector, cap)
        finally:
            # Picamera2 doesn't have release(); guard cleanup
            try:
                if pf == "Linux":
                    cap.stop()
                    cap.close()
                else:
                    cap.release()
            except Exception:
                pass
            cv2.destroyAllWindows()


# import cv2
# import mediapipe as mp
# import time
# from dataclasses import dataclass
# import logging
# import platform

# pf = platform.system()

# if pf == "Linux":
#     from picamera2 import Picamera2 

# #from preview_server import FrameBuffer, start_preview_server
# from randd.preview_server import FrameBuffer, start_preview_server


# logging.basicConfig(level=logging.INFO)

# CV_SHOW = False
# HTTP_SERVER = True
# DETECT_EVERY_N = 3
# model_path = './models/ssd_mobilenet_v2.tflite'

# BaseOptions = mp.tasks.BaseOptions
# ObjectDetector = mp.tasks.vision.ObjectDetector
# ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
# VisionRunningMode = mp.tasks.vision.RunningMode

# options = ObjectDetectorOptions(
#     base_options=BaseOptions(model_asset_path=model_path),
#     max_results=3,
#     running_mode=VisionRunningMode.VIDEO)


# port = 8000
# host = '0.0.0.0'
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

# @dataclass
# class FrameData:
#     frame_id: int
#     t_capture: float


# # function to draw labels and bounding boxes on the frame
# # function takes a frame and the frame_detections
# def draw_labels(frame, frame_dets):
#      for det in frame_dets:
#             cv2.rectangle(
#                 frame,
#                 (det.box.x1, det.box.y1),
#                 (det.box.x2, det.box.y2),
#                 (0,255,0),
#                 2,
#             )
#             cv2.putText(
#                 frame, str(det.label),
#                 (det.box.x1, det.box.y1),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA
#             )
#      return frame
     
# def capture_detections(raw_detections, out: list[CosmoDetection]) -> None:
#     out.clear()
#     for det in raw_detections:
#         # labels and scores
#         label = det.categories[0].category_name if det.categories else None
#         score = det.categories[0].score if det.categories else None

#         # box boundaries
#         x1 = det.bounding_box.origin_x
#         y1 = det.bounding_box.origin_y
#         x2 = det.bounding_box.origin_x + det.bounding_box.width
#         y2 = det.bounding_box.origin_y + det.bounding_box.height

#         out.append(
#             CosmoDetection(
#                 label=label,
#                 score=score,
#                 box=ObjBBOX(int(x1), int(y1), int(x2), int(y2)),
#             )
#         )


# def make_detections(detector, frame, frame_ts, enforce_conf_thresh = True, conf_thresh = 0.5):
#     try:
#         mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
#         detection_result = detector.detect_for_video(mp_image, frame_ts)
#         #print(detection_result)
#         # filter
#         dets = detection_result.detections or []
#         if enforce_conf_thresh:
#             dets = [d for d in dets if d.categories and d.categories[0].score >= conf_thresh]
#         return dets
#     except Exception:
#         # something here
#         logging.exception("make_detections failed (frame_ts=%s)", frame_ts)
#         return []

# def calculate_frame_ts(start, end):
#     # where ts is t0 is the start
#     return int((end - start) * 1000)

# def encode_frame(frame, publish):
#     ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
#     if not ok:
#         return
#     publish(buf.tobytes())


# def main(detector, cap):
#     #print(detector)
#     t0 = time.monotonic()
#     frame_id = 0
#     frame_detections=[]

#     while True:
#         if pf == "Linux":
#             frame = cap.capture_array()
#             print(frame.shape, frame.dtype)
#         else:
#             ok, frame = cap.read()
#             if not ok: break
        
#         frame_id+=1
#         t_capture=time.monotonic()
#         #FrameData(frame_id=frame_id, t_capture=t_capture)
        
#         #rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         frame_timestamp_ms = calculate_frame_ts(t0, t_capture)
#         #print(rgb)
#         #print(frame_timestamp_ms)

#         detect = (frame_id % DETECT_EVERY_N == 0)
#         if detect:
#             if pf == "Linux":
#                 rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
#             else:
#                 rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
#             raw_detections = make_detections(detector, rgb, frame_timestamp_ms)
#             #print(raw_detections)
#             #frame_detections = capture_detections(raw_detections)
#             capture_detections(raw_detections, frame_detections)


#         encode_needed = HTTP_SERVER and framebuf.should_encode(2.0)
#         need_overlay = CV_SHOW or encode_needed

#         if need_overlay:
#             draw_labels(frame, frame_detections)

#         if encode_needed:
#             preview = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
#             encode_frame(preview, framebuf.update)

#         if CV_SHOW:
#             cv2.imshow("frame", frame)
#             if cv2.waitKey(1) == 27: break

# if __name__ == "__main__":

#     with ObjectDetector.create_from_options(options) as detector:
        
#         if pf == "Linux":
#             cap = Picamera2()
#             cap.configure(cap.create_preview_configuration(main={"size": (640,480)}))
#             cap.start()
#         else:
#             cap = cv2.VideoCapture(0)


#         try:
#             main(detector, cap)
#         finally:
#             cap.release()
#             cv2.destroyAllWindows()