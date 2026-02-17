# vision_refactor_2.py  (Raspberry Pi only)
import os
import time
import logging
from dataclasses import dataclass
import numpy as np
import cv2
from randd.preview_server import FrameBuffer, start_preview_server

# Picamera2 (libcamera)
from picamera2 import Picamera2

# TFLite interpreter (prefer lightweight tflite_runtime on Pi)
try:
    from ai_edge_litert.interpreter import Interpreter
    _TFLITE_BACKEND = "ai-edge-litert"
except Exception:
    try:
        from tflite_runtime.interpreter import Interpreter
        _TFLITE_BACKEND = "tflite_runtime"
    except Exception:
        from tensorflow.lite.python.interpreter import Interpreter
        _TFLITE_BACKEND = "tensorflow.lite"


# ---------------- logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    force=True,
)
log = logging.getLogger("vision_refactor_2")

log.info("Boot: starting")
log.info("Versions: cv2=%s", getattr(cv2, "__version__", "unknown"))
log.info("TFLite backend: %s", _TFLITE_BACKEND)

# ---------------- config ----------------
CV_SHOW = False
HTTP_SERVER = True
DETECT_EVERY_N = 3

MODEL_PATH = os.getenv("COSMO_MODEL_PATH", "./models/ssd_mobilenet_v2.tflite")
LABELS_PATH = os.getenv("COSMO_LABELS_PATH", "")  # optional

# Camera settings (preview stream size)
CAM_W = int(os.getenv("COSMO_CAM_W", "640"))
CAM_H = int(os.getenv("COSMO_CAM_H", "480"))

# Inference tuning
CONF_THRESH = float(os.getenv("COSMO_CONF_THRESH", "0.5"))
MAX_RESULTS = int(os.getenv("COSMO_MAX_RESULTS", "3"))
TFLITE_THREADS = int(os.getenv("COSMO_TFLITE_THREADS", "2"))

# Preview server
port = int(os.getenv("COSMO_PREVIEW_PORT", "8000"))
host = os.getenv("COSMO_PREVIEW_HOST", "0.0.0.0")

framebuf = FrameBuffer()
log.info("HTTP_SERVER=%s host=%s port=%s", HTTP_SERVER, host, port)
if HTTP_SERVER:
    start_preview_server(framebuf=framebuf, host=host, port=port)
    log.info("Preview server started")


# ---------------- data types ----------------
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


# ---------------- helpers ----------------
def clamp_int(v, lo, hi):
    return int(max(lo, min(hi, v)))

def load_labels(path: str) -> list[str] | None:
    if not path:
        # common defaults if present
        for p in ("./models/labels.txt", "./models/labelmap.txt", "./models/coco_labels.txt"):
            if os.path.exists(p):
                path = p
                break
    if not path or not os.path.exists(path):
        return None

    labels: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            # allow "0 person" style lines
            parts = s.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1])
            else:
                labels.append(s)
    return labels or None

def draw_labels(frame_bgr, dets: list[CosmoDetection]):
    for det in dets:
        cv2.rectangle(
            frame_bgr,
            (det.box.x1, det.box.y1),
            (det.box.x2, det.box.y2),
            (0, 255, 0),
            2,
        )
        txt = det.label if det.label is not None else "?"
        if det.score is not None:
            txt = f"{txt} {det.score:.2f}"
        cv2.putText(
            frame_bgr,
            txt,
            (det.box.x1, max(0, det.box.y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return frame_bgr

def encode_frame(frame_bgr, publish):
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        log.warning("JPEG encode failed")
        return
    publish(buf.tobytes())


# ---------------- capture: Picamera2 ----------------
class PiCamera2Capture:
    """
    Picamera2 -> numpy RGB -> convert to OpenCV BGR
    Exposes .read()/.release() like cv2.VideoCapture
    """
    def __init__(self, width=640, height=480, fps=30):
        self.picam2 = Picamera2()

        # Main stream in RGB for easy numpy handling
        cfg = self.picam2.create_preview_configuration(
            main={"size": (width, height), "format": "RGB888"}
        )
        self.picam2.configure(cfg)

        # Attempt to request FPS (non-fatal if control isn't supported)
        try:
            frame_us = int(1_000_000 / max(1, int(fps)))
            self.picam2.set_controls({"FrameDurationLimits": (frame_us, frame_us)})
        except Exception:
            log.warning("Camera: could not set FPS control; using default")

        self.picam2.start()
        time.sleep(0.15)  # short warm-up

    def read(self):
        try:
            rgb = self.picam2.capture_array()
            if rgb is None:
                return False, None
            # RGB -> BGR for OpenCV
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return True, frame
        except Exception:
            log.exception("PiCamera2Capture.read() failed")
            return False, None

    def isOpened(self):
        return True

    def release(self):
        try:
            self.picam2.stop()
        except Exception:
            pass
        try:
            self.picam2.close()
        except Exception:
            pass


def open_capture(log):
    log.info("Capture: using Picamera2 (libcamera)")
    return PiCamera2Capture(width=CAM_W, height=CAM_H, fps=30)


# ---------------- TFLite object detector ----------------
class TFLiteObjectDetector:
    def __init__(self, model_path: str, labels_path: str = "", num_threads: int = 2):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.labels = load_labels(labels_path)
        if self.labels:
            log.info("Labels: loaded %d labels", len(self.labels))
        else:
            log.info("Labels: none found (will use class IDs)")

        self.interpreter = Interpreter(model_path=model_path, num_threads=num_threads)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        in0 = self.input_details[0]
        self.in_index = in0["index"]
        self.in_shape = tuple(in0["shape"])  # (1, H, W, C)
        self.in_h = int(self.in_shape[1])
        self.in_w = int(self.in_shape[2])
        self.in_dtype = in0["dtype"]
        self.in_quant = in0.get("quantization", (0.0, 0))

        log.info(
            "TFLite model loaded: input shape=%s dtype=%s threads=%d",
            self.in_shape, self.in_dtype, num_threads
        )
        for i, od in enumerate(self.output_details):
            log.info(
                "TFLite output[%d]: name=%s shape=%s dtype=%s quant=%s",
                i, od.get("name"), od.get("shape"), od.get("dtype"), od.get("quantization")
            )

    def close(self):
        # Interpreter doesn't require explicit close; keep for symmetry
        self.interpreter = None

    @staticmethod
    def _dequantize(arr: np.ndarray, details: dict) -> np.ndarray:
        scale, zero = details.get("quantization", (0.0, 0))
        if scale and scale > 0:
            return (arr.astype(np.float32) - float(zero)) * float(scale)
        return arr

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        # Convert to RGB and resize to model input size
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)

        # Add batch dimension
        x = resized[np.newaxis, :, :, :]

        # Quantize / normalize depending on input dtype
        if self.in_dtype == np.float32:
            x = x.astype(np.float32)
            # Most float models accept [0,1]
            x = x / 255.0
            return x

        # uint8 / int8 quantized models
        x_f = x.astype(np.float32)
        scale, zero = self.in_quant
        if scale and scale > 0:
            x_q = (x_f / float(scale) + float(zero)).round()
        else:
            x_q = x_f  # assume 0..255 matches uint8 input

        if self.in_dtype == np.uint8:
            x_q = np.clip(x_q, 0, 255).astype(np.uint8)
        else:
            # int8
            x_q = np.clip(x_q, -128, 127).astype(np.int8)
        return x_q

    def _parse_outputs(self, outs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """
        Tries to interpret common SSD-style outputs:
          boxes: [1, N, 4] (ymin,xmin,ymax,xmax) normalized
          classes: [1, N]
          scores: [1, N]
          num_detections: [1] or scalar
        Assumes standard order if present; falls back to heuristics.
        """
        # Standard TFLite SSD postprocess usually returns 4 outputs
        if len(outs) >= 4:
            boxes = outs[0]
            classes = outs[1]
            scores = outs[2]
            num = outs[3]
        else:
            # Heuristic fallback
            boxes = None
            classes = None
            scores = None
            num = None

            for t in outs:
                tt = np.array(t)
                if tt.ndim >= 2 and tt.shape[-1] == 4:
                    boxes = tt
                elif tt.size == 1:
                    num = tt
                else:
                    # could be scores or classes
                    pass

            # pick remaining tensors for classes/scores
            remaining = [np.array(t) for t in outs if (boxes is None or not np.array_equal(t, boxes))]
            # prefer float as scores
            floats = [t for t in remaining if t.dtype in (np.float32, np.float16)]
            nonfloats = [t for t in remaining if t.dtype not in (np.float32, np.float16)]
            if floats:
                scores = floats[0]
            if nonfloats:
                classes = nonfloats[0]

            if boxes is None or scores is None:
                raise RuntimeError("Could not parse TFLite outputs (unexpected output tensors)")

        # Squeeze batch dims
        boxes = np.squeeze(boxes, axis=0) if boxes.ndim == 3 else boxes
        classes = np.squeeze(classes, axis=0) if classes is not None and classes.ndim >= 2 else classes
        scores = np.squeeze(scores, axis=0) if scores is not None and scores.ndim >= 2 else scores

        # num detections
        if num is None:
            n = int(boxes.shape[0])
        else:
            num = np.array(num).reshape(-1)
            n = int(num[0]) if num.size else int(boxes.shape[0])

        # Ensure shapes
        boxes = boxes.reshape(-1, 4)
        if classes is None:
            classes = np.zeros((boxes.shape[0],), dtype=np.int32)
        else:
            classes = classes.reshape(-1)
        if scores is None:
            scores = np.ones((boxes.shape[0],), dtype=np.float32)
        else:
            scores = scores.reshape(-1)

        return boxes, classes, scores, n

    def detect(self, frame_bgr: np.ndarray, conf_thresh: float = 0.5, max_results: int = 3) -> list[CosmoDetection]:
        inp = self._preprocess(frame_bgr)
        self.interpreter.set_tensor(self.in_index, inp)
        self.interpreter.invoke()

        # Read + dequant outputs if needed
        outs: list[np.ndarray] = []
        for od in self.output_details:
            t = self.interpreter.get_tensor(od["index"])
            t = self._dequantize(t, od)
            outs.append(t)

        boxes, classes, scores, n = self._parse_outputs(outs)

        h, w = frame_bgr.shape[:2]
        dets: list[CosmoDetection] = []

        # Sort by score descending, then take top max_results after threshold
        idxs = np.argsort(-scores[:n])
        for i in idxs:
            s = float(scores[i])
            if s < conf_thresh:
                continue
            cid = int(classes[i])

            # normalized ymin,xmin,ymax,xmax
            ymin, xmin, ymax, xmax = [float(x) for x in boxes[i]]
            x1 = clamp_int(xmin * w, 0, w - 1)
            y1 = clamp_int(ymin * h, 0, h - 1)
            x2 = clamp_int(xmax * w, 0, w - 1)
            y2 = clamp_int(ymax * h, 0, h - 1)

            label = None
            if self.labels:
                # try both 0-based and 1-based indexing
                if 0 <= cid < len(self.labels):
                    label = self.labels[cid]
                elif 1 <= cid <= len(self.labels):
                    label = self.labels[cid - 1]
                else:
                    label = f"id_{cid}"
            else:
                label = f"id_{cid}"

            dets.append(CosmoDetection(label=label, score=s, box=ObjBBOX(x1, y1, x2, y2)))
            if len(dets) >= max_results:
                break

        return dets


# ---------------- main loop ----------------
def calculate_frame_ts(start, now):
    return int((now - start) * 1000)

def main(detector: TFLiteObjectDetector, cap: PiCamera2Capture):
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
            try:
                dets = detector.detect(frame, conf_thresh=CONF_THRESH, max_results=MAX_RESULTS)
                frame_detections[:] = dets
                infer_count += 1
                if infer_count == 1:
                    log.info("First inference OK (ts_ms=%d) dets=%d", frame_timestamp_ms, len(dets))
            except Exception:
                log.exception("Inference failed (ts_ms=%d)", frame_timestamp_ms)
                frame_detections.clear()

        encode_needed = HTTP_SERVER and framebuf.should_encode(2.0)
        need_overlay = CV_SHOW or encode_needed

        if need_overlay and frame_detections:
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
        log.info("Creating TFLiteObjectDetector (model_path=%s)", MODEL_PATH)
        detector = TFLiteObjectDetector(
            model_path=MODEL_PATH,
            labels_path=LABELS_PATH,
            num_threads=TFLITE_THREADS,
        )
        log.info("TFLiteObjectDetector created OK")

        cap = open_capture(log)
        try:
            main(detector, cap)
        finally:
            cap.release()
            cv2.destroyAllWindows()
            detector.close()

    except Exception:
        log.exception("Fatal error in __main__")
        raise
