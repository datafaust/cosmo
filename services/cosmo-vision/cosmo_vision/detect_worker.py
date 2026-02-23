# /cosmo-vision/cosmo_vision/detect_worker.py
from pathlib import Path
import mediapipe as mp
import cv2
import logging
from threading import Event
from .framebuffer import FrameBuffer, CosmoDetection, ObjBBOX
from time import perf_counter, monotonic, sleep
import platform
import requests

platf = platform.system()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("object-detector")

THIS_DIR = Path(__file__).resolve().parent          # .../cosmo/randd
REPO_ROOT = THIS_DIR.parent                         # .../cosmo
MODEL_PATH = REPO_ROOT / "models" / "ssd_mobilenet_v2.tflite"
model_path = str(MODEL_PATH)
LOG_EVERY_N = 30

TARGET_HZ = 2
det_period = 1.0 / TARGET_HZ # for 3 will be .333


BaseOptions = mp.tasks.BaseOptions
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    max_results=3,
    running_mode=VisionRunningMode.VIDEO,
    category_allowlist=["person", "cat", "stove", "refrigerator", "oven", "microwave"],
)
# pacer for detection loop - returns true when it's time to do detection based on the target hz
class Pacer:
    """
    A simple fixed-rate pacer.
    - Maintains internal next_t (persistent across calls)
    - Sleeps until next tick
    - If late, skips missed ticks to stay on cadence
    - Can wake early if stop is set (optional)
    """
    def __init__(self, period_s: float, start_t = None):
        self.period_s = float(period_s)
        self.next_t = monotonic() if start_t is None else float(start_t)

    def wait(self, stop = None) -> bool:
        """
        Blocks until it's time for the next tick.
        Returns True when it's time to run detection.
        Returns False if stop was set while waiting.
        """
        while True:
            now = monotonic()
            dt = self.next_t - now

            # Too early -> wait
            if dt > 0:
                if stop is None:
                    sleep(dt)
                else:
                    # Event.wait(dt) returns True if stop was set during wait
                    if stop.wait(dt):
                        return False
                continue

            # We're at/after next_t. If very late, skip missed periods.
            lag = now - self.next_t
            if lag >= self.period_s:
                missed = int(lag // self.period_s)
                self.next_t += missed * self.period_s

            # Schedule the next tick (one period ahead)
            self.next_t += self.period_s
            return True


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

def parse_server_dets(dets_json) -> list[CosmoDetection]:
    out: list[CosmoDetection] = []
    for d in dets_json or []:
        try:
            label = str(d.get("label", "obj"))
            score = float(d.get("score", 0.0))
            x1, y1, x2, y2 = d.get("bbox_xyxy", [0, 0, 0, 0])
            out.append(CosmoDetection(label=label, score=score, box=ObjBBOX(int(x1), int(y1), int(x2), int(y2))))
        except Exception:
            continue
    return out


def calculate_frame_ts(start, end):
    return int((end - start) * 1000)

sess = requests.Session()  # for connection pooling
threshold = 0.45
max_results = 3
url = "http://10.2.1.137:8008/object/detect"  # TODO: config
timeout_s = 2.0

# detection consumer
# 1. must accept a detector object (mediapipe or whatever)
# 2. while loop or not stop runs detections
def detection_consumer(store: FrameBuffer, stop: Event, detector, platf):
    pacer = Pacer(det_period)

    last_seq = -1  # <-- persist across iterations

    while not stop.is_set():
        if not pacer.wait(stop):
            break

        jpg, seq = store.read_latest_jpeg()

        # skip if no jpeg yet or it's the same one as last tick
        if not jpg or seq == last_seq:
            continue
        last_seq = seq

        files = {"image": ("frame.jpg", jpg, "image/jpeg")}
        data = {"threshold": str(threshold), "max_results": str(max_results)}

        try:
            r = sess.post(url, files=files, data=data, timeout=timeout_s)
            r.raise_for_status()
            dets_json = r.json()
            dets = parse_server_dets(dets_json)

            # publish to shared store for preview overlay
            store.update_detections(dets, ts=monotonic())

        except requests.exceptions.Timeout:
            log.warning("Detection request timed out")
            store.update_detections([], ts=monotonic())
        except requests.exceptions.RequestException as e:
            log.warning("detection request failed: %s", e)
            store.update_detections([], ts=monotonic())

        # # -------- IF REMOTE FRAME MUST BE JPEG TO TRANSMIT ------
        # f, seq = store.wait_latest_frame(last, timeout=0.5)
        # if f is None:
        #     continue
        # last = seq

        # t_now = perf_counter()
        # if f.capture_pc:
        #     tot_age += (t_now - f.capture_pc)

        # # Pi camera is configured as RGB888 -> already RGB
        # if platf == "Linux":
        #     frame_rgb = f.latest_frame
        # else:
        #     t_cvt0 = perf_counter()
        #     frame_rgb = cv2.cvtColor(f.latest_frame, cv2.COLOR_BGR2RGB)
        #     tot_cvt += (perf_counter() - t_cvt0)

        # ##------ TODO: HERE IS WHERE REMOTE WILL DEFAULT AND LOCAL IS BACKUP --------------
        # # make detections on f.latest_frame using the detector object
        # t_inf0 = perf_counter()
        # raw_detections = make_detections(detector, frame_rgb, f.capture_time)
        # tot_inf += (perf_counter() - t_inf0)

        # # take raw detections and capture the detections we care about
        # capture_detections(raw_detections, frame_detections)

        # det_n += 1
        # if det_n % LOG_EVERY_N == 0:
        #     elapsed = perf_counter() - win_t0
        #     fps = det_n / elapsed if elapsed > 0 else 0.0
        #     avg_cvt_ms = (tot_cvt / det_n) * 1000.0
        #     avg_inf_ms = (tot_inf / det_n) * 1000.0
        #     avg_age_ms = (tot_age / det_n) * 1000.0
        #     log.info(
        #         "detperf fps=%.1f | cvt=%.2fms infer=%.2fms age=%.2fms (n=%d)",
        #         fps, avg_cvt_ms, avg_inf_ms, avg_age_ms, det_n
        #     )
        #     det_n = 0
        #     tot_cvt = 0.0
        #     tot_inf = 0.0
        #     tot_age = 0.0
        #     win_t0 = perf_counter()

        ##### ------------------REMOTE OR LOCAL -------------------------------------------


def run_detection_consumer(store: FrameBuffer, stop: Event, platf: str):
    with mp.tasks.vision.ObjectDetector.create_from_options(options) as detector:
        detection_consumer(store, stop, detector, platf)
