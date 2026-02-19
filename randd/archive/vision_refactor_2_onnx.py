# vision_refactor_2_onnx.py
import cv2
import time
from dataclasses import dataclass
import logging
import os, sys, shutil, subprocess
import numpy as np

# NEW: ONNX Runtime (replaces MediaPipe)
import onnxruntime as ort


class RpiCamVidCapture:
    """
    rpicam-vid -> MJPEG stdout -> decode -> OpenCV BGR frames
    """
    def __init__(self, width=640, height=480, fps=30):
        cmd = [
            "rpicam-vid",
            "-t", "0",                 # run forever
            "--nopreview",
            "--codec", "mjpeg",
            "--width", str(width),
            "--height", str(height),
            "--framerate", str(fps),
            "-o", "-",                 # write to stdout
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,   # or PIPE if you want logs
            bufsize=0,
        )
        self.buf = bytearray()

    def read(self):
        if self.proc.poll() is not None:
            return False, None

        # read a chunk of MJPEG stream
        chunk = self.proc.stdout.read(4096)
        if not chunk:
            return False, None
        self.buf.extend(chunk)

        # find a complete JPEG frame (FFD8 ... FFD9)
        start = self.buf.find(b"\xff\xd8")
        end = self.buf.find(b"\xff\xd9", start + 2)

        if start == -1 or end == -1:
            return True, None  # not enough data yet

        jpg = self.buf[start:end + 2]
        del self.buf[:end + 2]

        arr = np.frombuffer(jpg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR
        return (frame is not None), frame

    def isOpened(self):
        return self.proc.poll() is None

    def release(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=2)
        except Exception:
            pass


def open_capture(log, prefer_rpicam=None):
    """
    Returns an object with .read() and .release().
    prefer_rpicam:
      - True: force rpicam-vid
      - False: force OpenCV
      - None: auto
    """
    if prefer_rpicam is None:
        prefer_rpicam = os.getenv("COSMO_CAPTURE", "").lower() in ("rpicam", "rpi", "1", "true")

    if prefer_rpicam:
        if shutil.which("rpicam-vid") is None:
            raise RuntimeError("COSMO_CAPTURE=rpicam but rpicam-vid not found")
        log.info("Capture: using rpicam-vid MJPEG")
        return RpiCamVidCapture(width=640, height=480, fps=30)

    # Try OpenCV first (Mac / USB webcam / sometimes Pi if V4L2 works)
    log.info("Capture: trying OpenCV VideoCapture(0)")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        cap = None

    if cap is not None:
        ok, frame = cap.read()
        if ok and frame is not None:
            log.info("Capture: OpenCV works")
            return cap
        log.warning("Capture: OpenCV opened but first read failed; falling back if possible")
        cap.release()

    # Auto fallback on Linux if rpicam-vid available
    if sys.platform.startswith("linux") and shutil.which("rpicam-vid") is not None:
        log.info("Capture: falling back to rpicam-vid MJPEG")
        return RpiCamVidCapture(width=640, height=480, fps=30)

    raise RuntimeError("No working capture backend found (OpenCV failed and rpicam-vid unavailable)")


from randd.preview_server import FrameBuffer, start_preview_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    force=True,
)
log = logging.getLogger("vision_refactor_2")

log.info("Boot: starting")
log.info("Versions: cv2=%s", getattr(cv2, "__version__", "unknown"))
log.info("Versions: onnxruntime=%s", getattr(ort, "__version__", "unknown"))

CV_SHOW = True
HTTP_SERVER = True
DETECT_EVERY_N = 3

# CHANGED: default model path now ONNX (override with COSMO_MODEL if you want)
model_path = os.getenv("COSMO_MODEL", "./models/ssd_mobilenet_v2.onnx")

port = 8000
host = "0.0.0.0"
framebuf = FrameBuffer()
log.info("HTTP_SERVER=%s host=%s port=%s", HTTP_SERVER, host, port)
if HTTP_SERVER:
    start_preview_server(framebuf=framebuf, host=host, port=port)
    log.info("Preview server started")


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

@dataclass
class FrameData:
    frame_id: int
    t_capture: float


def draw_labels(frame, frame_dets):
    for det in frame_dets:
        cv2.rectangle(
            frame,
            (det.box.x1, det.box.y1),
            (det.box.x2, det.box.y2),
            (0, 255, 0),
            2,
        )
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


# --- NEW: Minimal ONNX detector wrapper ---------------------------------------

# A simple COCO label list (index 0 is background). If your model isn't COCO,
# you'll still get numeric labels instead of names.
COCO_LABELS = [
    "background",
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
    "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

class OnnxObjectDetector:
    """
    Tries to support common ONNX SSD-style outputs:
      A) detection_boxes, detection_scores, detection_classes, num_detections
         - boxes typically normalized [y1,x1,y2,x2]
      B) boxes, scores, labels (or similar), where boxes are [x1,y1,x2,y2] or [y1,x1,y2,x2]
    """
    def __init__(self, model_path: str, providers: list[str] | None = None):
        if not os.path.exists(model_path):
            raise RuntimeError(f"ONNX model not found: {model_path}")

        # Providers: keep CPU default; allow override via env if you want
        if providers is None:
            env_provider = os.getenv("COSMO_ORT_PROVIDER", "").strip()
            if env_provider:
                providers = [p.strip() for p in env_provider.split(",") if p.strip()]
            else:
                providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3  # reduce ORT noise
        self.sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)

        self.input = self.sess.get_inputs()[0]
        self.in_name = self.input.name
        self.in_shape = list(self.input.shape)  # typically [1,3,H,W] or [1,H,W,3]
        self.in_type = self.input.type

        # Determine expected layout + fixed input size (if provided)
        self.nchw = (len(self.in_shape) == 4 and (self.in_shape[1] == 3 or self.in_shape[1] is None))
        self.nhwc = (len(self.in_shape) == 4 and (self.in_shape[-1] == 3 or self.in_shape[-1] is None))
        if not (self.nchw or self.nhwc):
            # Fallback assumption: NCHW
            self.nchw = True
            self.nhwc = False

        if self.nchw:
            self.in_h = self.in_shape[2] if isinstance(self.in_shape[2], int) else None
            self.in_w = self.in_shape[3] if isinstance(self.in_shape[3], int) else None
        else:
            self.in_h = self.in_shape[1] if isinstance(self.in_shape[1], int) else None
            self.in_w = self.in_shape[2] if isinstance(self.in_shape[2], int) else None

        self.outs = self.sess.get_outputs()
        self.out_names = [o.name for o in self.outs]

        log.info(
            "ONNX: input=%s shape=%s layout=%s providers=%s outputs=%s",
            self.in_name,
            self.in_shape,
            "NCHW" if self.nchw else "NHWC",
            self.sess.get_providers(),
            self.out_names,
        )

    def _preprocess(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
        """
        Returns (input_tensor, orig_h, orig_w). Minimal, generic preprocessing:
          - resize to model input size if fixed
          - scale to float32 [0,1]
          - layout to match model (NCHW or NHWC)
        """
        orig_h, orig_w = frame_rgb.shape[:2]

        img = frame_rgb
        if self.in_w and self.in_h and (orig_w != self.in_w or orig_h != self.in_h):
            img = cv2.resize(img, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)

        x = img.astype(np.float32) / 255.0

        if self.nchw:
            x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
        # add batch dim
        x = np.expand_dims(x, axis=0)
        return x, orig_h, orig_w

    def _label_name(self, cls_id: int) -> str:
        if 0 <= cls_id < len(COCO_LABELS):
            return COCO_LABELS[cls_id]
        return str(cls_id)

    def detect(self, frame_rgb: np.ndarray, conf_thresh: float = 0.5, max_results: int = 3):
        """
        Returns list of dicts: {"label": str, "score": float, "box": (x1,y1,x2,y2)}
        """
        x, orig_h, orig_w = self._preprocess(frame_rgb)

        out_vals = self.sess.run(None, {self.in_name: x})
        out_map = dict(zip(self.out_names, out_vals))

        dets = []

        # Pattern A: TF-OD style
        if {"detection_boxes", "detection_scores", "detection_classes"}.issubset(out_map.keys()):
            boxes = out_map["detection_boxes"]      # [1,N,4] normalized
            scores = out_map["detection_scores"]    # [1,N]
            classes = out_map["detection_classes"]  # [1,N]
            # num_detections optional
            n = int(out_map.get("num_detections", [[boxes.shape[1]]])[0][0])

            boxes = np.array(boxes)[0][:n]
            scores = np.array(scores)[0][:n]
            classes = np.array(classes)[0][:n]

            # boxes often [y1,x1,y2,x2] normalized 0..1
            for i in range(n):
                score = float(scores[i])
                if score < conf_thresh:
                    continue
                cls_id = int(classes[i])
                y1, x1, y2, x2 = [float(v) for v in boxes[i]]
                x1i = int(x1 * orig_w)
                x2i = int(x2 * orig_w)
                y1i = int(y1 * orig_h)
                y2i = int(y2 * orig_h)
                dets.append(
                    {"label": self._label_name(cls_id), "score": score, "box": (x1i, y1i, x2i, y2i)}
                )

        else:
            # Pattern B: try to infer boxes/scores/labels from common 3-output SSD layouts
            # Heuristic: find first [1,N,4] or [N,4] as boxes, first [1,N] as scores, first [1,N] or [1,N,1] as labels
            boxes = None
            scores = None
            labels = None

            for name, val in out_map.items():
                arr = np.array(val)
                if boxes is None and (arr.ndim == 3 and arr.shape[-1] == 4):
                    boxes = arr[0]
                    boxes_name = name
                elif boxes is None and (arr.ndim == 2 and arr.shape[-1] == 4):
                    boxes = arr
                    boxes_name = name

            for name, val in out_map.items():
                arr = np.array(val)
                if scores is None and (arr.ndim == 2 and arr.shape[0] == 1):
                    scores = arr[0]
                    scores_name = name

            for name, val in out_map.items():
                arr = np.array(val)
                if labels is None:
                    if arr.ndim == 2 and arr.shape[0] == 1:
                        labels = arr[0]
                        labels_name = name
                    elif arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[-1] == 1:
                        labels = arr[0, :, 0]
                        labels_name = name

            if boxes is None or scores is None or labels is None:
                # If we can't parse, return nothing but log once-ish
                log.warning("ONNX: could not parse outputs into boxes/scores/labels. outputs=%s", self.out_names)
                return []

            n = min(len(scores), len(labels), len(boxes))

            # Determine whether boxes look normalized (all <= 1.5) vs absolute
            # Also guess coordinate order: if x2 < x1 often, might be yxyx vs xyxy confusion.
            sample = boxes[: min(n, 10)]
            maxv = float(np.max(sample)) if sample.size else 0.0
            normalized = maxv <= 1.5

            # If model input size is fixed, map absolute coords from that size back to orig
            in_w = self.in_w or orig_w
            in_h = self.in_h or orig_h
            sx = orig_w / float(in_w)
            sy = orig_h / float(in_h)

            for i in range(n):
                score = float(scores[i])
                if score < conf_thresh:
                    continue
                cls_id = int(labels[i])

                b = [float(v) for v in boxes[i]]

                # Try interpret as [x1,y1,x2,y2]; if that seems inverted often, switch to [y1,x1,y2,x2]
                x1, y1, x2, y2 = b
                if x2 < x1 or y2 < y1:
                    # maybe [y1,x1,y2,x2]
                    y1, x1, y2, x2 = b

                if normalized:
                    x1i = int(x1 * orig_w)
                    x2i = int(x2 * orig_w)
                    y1i = int(y1 * orig_h)
                    y2i = int(y2 * orig_h)
                else:
                    x1i = int(x1 * sx)
                    x2i = int(x2 * sx)
                    y1i = int(y1 * sy)
                    y2i = int(y2 * sy)

                dets.append(
                    {"label": self._label_name(cls_id), "score": score, "box": (x1i, y1i, x2i, y2i)}
                )

        # sort + cap
        dets.sort(key=lambda d: (d.get("score") or 0.0), reverse=True)
        return dets[:max_results]


# --- Existing post-processing kept, but adapted to ONNX dict outputs ----------

def capture_detections(raw_detections, out: list[CosmoDetection]) -> None:
    """
    raw_detections: list of dicts {"label": str|None, "score": float|None, "box": (x1,y1,x2,y2)}
    """
    out.clear()
    for det in raw_detections:
        label = det.get("label", None)
        score = det.get("score", None)
        x1, y1, x2, y2 = det.get("box", (0, 0, 0, 0))

        out.append(
            CosmoDetection(
                label=label,
                score=float(score) if score is not None else None,
                box=ObjBBOX(int(x1), int(y1), int(x2), int(y2)),
            )
        )

def make_detections(detector, frame_rgb, frame_ts, enforce_conf_thresh=True, conf_thresh=0.5):
    """
    Kept signature for minimal diffs. frame_ts is unused for ONNX.
    Returns list of dicts compatible with capture_detections().
    """
    try:
        # detector already applies conf_thresh + max_results
        thr = conf_thresh if enforce_conf_thresh else 0.0
        return detector.detect(frame_rgb, conf_thresh=thr, max_results=3)
    except Exception:
        log.exception("make_detections failed (frame_ts=%s)", frame_ts)
        return []

def calculate_frame_ts(start, end):
    return int((end - start) * 1000)

def encode_frame(frame, publish):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        log.warning("JPEG encode failed")
        return
    publish(buf.tobytes())

def main(detector, cap):
    log.info("Entering main loop")
    t0 = time.monotonic()
    frame_id = 0
    frame_detections: list[CosmoDetection] = []
    infer_count = 0

    last_beat = time.monotonic()
    last_fps_t = time.monotonic()
    last_fps_frame = 0

    while True:
        ok, frame = cap.read()
        frame_id += 1
        t_capture = time.monotonic()

        if not ok:
            log.error("cap.read() failed at frame_id=%d", frame_id)
            break

        if frame is None:
            continue

        if frame_id == 1:
            log.info(
                "First read: ok=%s shape=%s dtype=%s",
                ok,
                getattr(frame, "shape", None),
                getattr(frame, "dtype", None),
            )

        frame_timestamp_ms = calculate_frame_ts(t0, t_capture)

        detect = (frame_id % DETECT_EVERY_N == 0)
        if detect:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_detections = make_detections(detector, rgb, frame_timestamp_ms)
            capture_detections(raw_detections, frame_detections)

            infer_count += 1
            if infer_count == 1:
                log.info("First inference OK (ts_ms=%d) dets=%d", frame_timestamp_ms, len(raw_detections))

        encode_needed = HTTP_SERVER and framebuf.should_encode(2.0)
        need_overlay = CV_SHOW or encode_needed

        if need_overlay:
            draw_labels(frame, frame_detections)

        if encode_needed:
            preview = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            encode_frame(preview, framebuf.update)

        if CV_SHOW:
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) == 27:
                log.info("ESC pressed, exiting")
                break

        # heartbeat every ~2s
        now = time.monotonic()
        if now - last_beat > 2.0:
            # rough FPS
            dt = now - last_fps_t
            frames = frame_id - last_fps_frame
            fps = frames / dt if dt > 0 else 0.0
            log.info(
                "Heartbeat: frame_id=%d infer_count=%d dets_cached=%d encode_needed=%s fps=%.1f",
                frame_id,
                infer_count,
                len(frame_detections),
                encode_needed,
                fps,
            )
            last_beat = now
            last_fps_t = now
            last_fps_frame = frame_id


if __name__ == "__main__":
    try:
        log.info("Creating ONNX detector (model_path=%s)", model_path)
        detector = OnnxObjectDetector(model_path=model_path)

        log.info("Opening camera index=0")
        cap = open_capture(log)
        try:
            main(detector, cap)
        finally:
            cap.release()
            cv2.destroyAllWindows()

    except Exception:
        log.exception("Fatal error in __main__")
        raise
