import cv2
import logging
import platform
from dataclasses import dataclass
import numpy as np
from matplotlib import pyplot as plt
from threading import Lock, Event, Thread, Condition
from collections import deque
from time import monotonic, sleep, perf_counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer, HTTPServer
from urllib.parse import urlparse
import mediapipe as mp

from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent          # .../cosmo/randd
REPO_ROOT = THIS_DIR.parent                         # .../cosmo
MODEL_PATH = REPO_ROOT / "models" / "ssd_mobilenet_v2.tflite"
model_path = str(MODEL_PATH)


BaseOptions = mp.tasks.BaseOptions
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions


VisionRunningMode = mp.tasks.vision.RunningMode

options = ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    max_results=3,
    running_mode=VisionRunningMode.VIDEO,
    category_allowlist=["person", "cat", "stove", "refrigerator", "oven", "microwave"],
)

@dataclass
class Frame:
    framed_id: int = 0
    capture_time: float = 0.0
    capture_pc: float = 0.0   # perf_counter timestamp right after capture
    latest_frame: np.ndarray = None


class FrameBuffer:
    def __init__(self, max_size=3):
        self._lock = Lock()
        self.cond = Condition(self._lock)
        self.frame_cond = Condition(self._lock)
        self._frames = deque(maxlen=max_size)
        self.frame_seq = 0
        self.max_size = max_size
        self.jpg = None
        self.seq = 0
        self.watchers = 0
        self.last_access = monotonic()

    def publish_frame(self, frame: Frame):
        with self.frame_cond:
            self._frames.append(frame)
            self.frame_seq += 1
            self.frame_cond.notify_all()

    def read_latest_frame(self):
        with self.frame_cond:
            if self._frames:
                return self._frames[-1]

    def wait_latest_frame(self, last_seq: int, timeout=1.0):
        with self.frame_cond:
            if self.frame_seq == last_seq:
                self.frame_cond.wait(timeout=timeout)
            if self.frame_seq == last_seq:
                return None, last_seq  # no new frame
            return (self._frames[-1] if self._frames else None), self.frame_seq

    # http server related methods ------
    def touch(self):
        with self.cond:
            self.last_access = monotonic()

    def should_encode(self, idle_seconds=2.0):
        now = monotonic()
        with self.cond:
            return (self.watchers > 0) or ((now - self.last_access) < idle_seconds)

    def add_watcher(self, delta):
        with self.cond:
            self.watchers = max(0, self.watchers + delta)
            self.last_access = monotonic()
            self.cond.notify_all()
            return self.watchers

    def update(self, jpg_bytes):
        with self.cond:
            self.jpg = jpg_bytes
            self.seq += 1
            self.cond.notify_all()

    def wait_for_new(self, last_seq, timeout=2.0):
        with self.cond:
            while self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.jpg, self.seq


@dataclass(frozen=True, slots=True)
class ObjBBOX:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True, slots=True)
class CosmoDetection:
    label: str
    score: float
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


def calculate_frame_ts(start, end):
    return int((end - start) * 1000)


# detection consumer
# 1. must accept a detector object (mediapipe or whatever)
# 2. while loop or not stop runs detections
def detection_consumer(store: FrameBuffer, stop: Event, detector):
    frame_detections: list[CosmoDetection] = []
    last = 0

    # ---- perf window (detection thread) ----
    det_n = 0
    tot_cvt = 0.0
    tot_inf = 0.0
    tot_age = 0.0
    win_t0 = perf_counter()

    while not stop.is_set():
        f, seq = store.wait_latest_frame(last, timeout=0.5)
        if f is None:
            continue
        last = seq

        t_now = perf_counter()
        if f.capture_pc:
            tot_age += (t_now - f.capture_pc)

        # Pi camera is configured as RGB888 -> already RGB
        if platf == "Linux":
            frame_rgb = f.latest_frame
        else:
            t_cvt0 = perf_counter()
            frame_rgb = cv2.cvtColor(f.latest_frame, cv2.COLOR_BGR2RGB)
            tot_cvt += (perf_counter() - t_cvt0)

        # make detections on f.latest_frame using the detector object
        t_inf0 = perf_counter()
        raw_detections = make_detections(detector, frame_rgb, f.capture_time)
        tot_inf += (perf_counter() - t_inf0)

        # take raw detections and capture the detections we care about
        capture_detections(raw_detections, frame_detections)

        det_n += 1
        if det_n % LOG_EVERY_N == 0:
            elapsed = perf_counter() - win_t0
            fps = det_n / elapsed if elapsed > 0 else 0.0
            avg_cvt_ms = (tot_cvt / det_n) * 1000.0
            avg_inf_ms = (tot_inf / det_n) * 1000.0
            avg_age_ms = (tot_age / det_n) * 1000.0
            log.info(
                "detperf fps=%.1f | cvt=%.2fms infer=%.2fms age=%.2fms (n=%d)",
                fps, avg_cvt_ms, avg_inf_ms, avg_age_ms, det_n
            )
            det_n = 0
            tot_cvt = 0.0
            tot_inf = 0.0
            tot_age = 0.0
            win_t0 = perf_counter()


def run_detection_consumer(store: FrameBuffer, stop: Event):
    with mp.tasks.vision.ObjectDetector.create_from_options(options) as detector:
        detection_consumer(store, stop, detector)


### ------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vision")

platf = platform.system()
if platf == "Linux":
    host = "0.0.0.0"
else:
    host = "127.0.0.1"
port = 8000

HTTP_SERVER = False


def make_preview_handler(framebuf: FrameBuffer):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path

            if path == "/" or path == "/index.html":
                html = ("""
<!doctype html>
<html>
  <head><meta charset="utf-8"><title>Cosmo Camera Preview</title></head>
  <body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
    <div style="padding:10px">
      Cosmo Camera Preview (faces + objects + HUD)
    </div>
    <img src="/stream.mjpg" style="max-width:100vw;max-height:90vh;display:block;margin:auto"/>
    <div style="padding:10px;font-size:12px;opacity:0.7">
      <a href="/stream.mjpg" style="color:#8cf">/stream.mjpg</a> |
      <a href="/snapshot.jpg" style="color:#8cf">/snapshot.jpg</a>
    </div>
  </body>
</html>
""").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/snapshot.jpg":
                framebuf.touch()
                jpg, _ = framebuf.wait_for_new(-1, timeout=1.0)
                if not jpg:
                    self.send_error(503, "No frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/stream.mjpg":
                print("New stream client connected")
                framebuf.add_watcher(+1)
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                last_seq = -1
                try:
                    while True:
                        jpg, seq = framebuf.wait_for_new(last_seq, timeout=2.0)
                        if not jpg:
                            sleep(0.05)
                            continue
                        last_seq = seq

                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("utf-8"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
                finally:
                    framebuf.add_watcher(-1)

            self.send_error(404, "Not found")

        def log_message(self, fmt, *args):
            return

    return Handler


def start_preview_server(framebuf: FrameBuffer, host: str, port: int):
    server = ThreadingHTTPServer((host, port), make_preview_handler(framebuf))
    t = Thread(target=server.serve_forever, daemon=True)
    t.start()
    print("server started at http://{}:{}".format(host, port))
    return server


def latest_consumer(store: FrameBuffer, stop: Event):
    last = 0
    while not stop.is_set():
        f, seq = store.wait_latest_frame(last, timeout=0.5)
        if f is None:
            continue
        last = seq


def encode_frame(frame_bgr, publish):
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return
    publish(buf.tobytes())


# performance ---------
LOG_EVERY_N = 30
class Perf:
    __slots__ = ("tot", "n_frames", "n_detect", "n_encode", "t_start")

    def __init__(self):
        self.tot = {
            "loop": 0.0,
            "publish": 0.0,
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
        self.t_start = perf_counter()

    def add(self, k, dt_s):
        self.tot[k] += dt_s

    def maybe_log(self, frame_id):
        if frame_id % LOG_EVERY_N != 0:
            return

        elapsed = perf_counter() - self.t_start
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
        self.t_start = perf_counter()


# main run for now ----
if platf == "Linux":
    from picamera2 import Picamera2


# initiate video stream based on os
if platf == "Linux":
    cap = Picamera2()
    cfg = cap.create_video_configuration(
        main={"size": (640, 360), "format": "RGB888"},
        raw=None,
        controls={"FrameDurationLimits": (100000, 100000)}  # 10 fps
    )
    cap.configure(cfg)
    cap.start()

    print("camera_configuration:", cap.camera_configuration())
else:
    cap = cv2.VideoCapture(0)


def frame_producer(store: FrameBuffer, cap, platf, stop: Event):
    frame_id = 0
    perf = Perf()
    t0 = monotonic()

    while not stop.is_set():
        t_loop0 = perf_counter()
        frame_id += 1

        # ----------------
        # CAPTURE timing
        # ----------------
        t_cap0 = perf_counter()
        if platf == "Linux":
            # do pi camera stuff
            frame = cap.capture_array()
            t_cap1 = perf_counter()
            perf.add("capture", t_cap1 - t_cap0)

            # ----------------
            # PUBLISH FRAME to store (for detection consumer and http server)
            # ----------------
            frame_ts_ms = calculate_frame_ts(t0, monotonic())
            t_pub0 = perf_counter()
            store.publish_frame(
                frame=Frame(
                    framed_id=frame_id,
                    capture_time=frame_ts_ms,
                    capture_pc=t_cap1,
                    latest_frame=frame,
                )
            )
            perf.add("publish", perf_counter() - t_pub0)

            # ----------------
            # ENCODE timing (preview server)
            # ----------------
            need_encode = store.should_encode()
            if need_encode:
                t_enc0 = perf_counter()
                encode_frame(frame, store.update)
                perf.add("encode", perf_counter() - t_enc0)
                perf.n_encode += 1

            # ----------------
            # LOOP timing + FPS window logging
            # ----------------
            perf.n_frames += 1
            perf.add("loop", perf_counter() - t_loop0)
            perf.maybe_log(frame_id)
        else:
            # use cv for windows/mac
            ok, frame = cap.read()
            if not ok: break

            frame_ts_ms = calculate_frame_ts(t0, monotonic())
            store.publish_frame(
                frame=Frame(framed_id=frame_id, capture_time=frame_ts_ms, latest_frame=frame)
            )

            need_encode = store.should_encode()
            if need_encode:
                encode_frame(frame, store.update)

            if not threaded_run:
                cv2.imshow("frame", frame)
                if cv2.waitKey(1) == 27:
                    break

    cap.release()
    cv2.destroyAllWindows()


threaded_run = True
if __name__ == "__main__":

    store = FrameBuffer()
    stop = Event()

    if HTTP_SERVER:
        start_preview_server(framebuf=store, host=host, port=port)

    if threaded_run:

        tprod = Thread(
            target=frame_producer,
            args=(store, cap, platf, stop),
            daemon=False
        )
        tcons_dummy = Thread(
            target=latest_consumer,
            args=(store, stop),
            daemon=True
        )

        tcons_odap = Thread(target=run_detection_consumer, args=(store, stop))

        tprod.start()
        tcons_dummy.start()
        tcons_odap.start()

        try:
            while tprod.is_alive():
                tprod.join(timeout=1.0)
        except KeyboardInterrupt:
            print("Stopping...")
            stop.set()
            tprod.join()

        sleep(1.0)

    else:
        start_preview_server(store, host, port).serve_forever()
