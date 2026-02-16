import cv2
import mediapipe as mp
import time
from dataclasses import dataclass
import logging

#from preview_server import FrameBuffer, start_preview_server
from randd.preview_server import FrameBuffer, start_preview_server


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    force=True,   # important if any library configures logging before you
)
log = logging.getLogger("vision_refactor_2")


log.info("Boot: starting")
log.info("Versions: cv2=%s", getattr(cv2, "__version__", "unknown"))
log.info("Versions: mediapipe=%s", getattr(mp, "__version__", "unknown"))


CV_SHOW = False
HTTP_SERVER = True
DETECT_EVERY_N = 3
model_path = './models/ssd_mobilenet_v2.tflite'

BaseOptions = mp.tasks.BaseOptions
ObjectDetector = mp.tasks.vision.ObjectDetector
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    max_results=3,
    running_mode=VisionRunningMode.VIDEO)


port = 8000
host = '127.0.0.1'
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


# function to draw labels and bounding boxes on the frame
# function takes a frame and the frame_detections
def draw_labels(frame, frame_dets):
     for det in frame_dets:
            cv2.rectangle(
                frame,
                (det.box.x1, det.box.y1),
                (det.box.x2, det.box.y2),
                (0,255,0),
                2,
            )
            cv2.putText(
                frame, str(det.label),
                (det.box.x1, det.box.y1),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA
            )
     return frame
     
def capture_detections(raw_detections, out: list[CosmoDetection]) -> None:
    out.clear()
    for det in raw_detections:
        # labels and scores
        label = det.categories[0].category_name if det.categories else None
        score = det.categories[0].score if det.categories else None

        # box boundaries
        x1 = det.bounding_box.origin_x
        y1 = det.bounding_box.origin_y
        x2 = det.bounding_box.origin_x + det.bounding_box.width
        y2 = det.bounding_box.origin_y + det.bounding_box.height

        out.append(
            CosmoDetection(
                label=label,
                score=score,
                box=ObjBBOX(int(x1), int(y1), int(x2), int(y2)),
            )
        )


def make_detections(detector, frame, frame_ts, enforce_conf_thresh = True, conf_thresh = 0.5):
    try:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        detection_result = detector.detect_for_video(mp_image, frame_ts)
        #print(detection_result)
        # filter
        dets = detection_result.detections or []
        if enforce_conf_thresh:
            dets = [d for d in dets if d.categories and d.categories[0].score >= conf_thresh]
        return dets
    except Exception:
        # something here
        logging.exception("make_detections failed (frame_ts=%s)", frame_ts)
        return []

def calculate_frame_ts(start, end):
    # where ts is t0 is the start
    return int((end - start) * 1000)

def encode_frame(frame, publish):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return
    publish(buf.tobytes())


def main(detector, cap):
    #print(detector)
    t0 = time.monotonic()
    frame_id = 0
    frame_detections=[]

    while True:
        ok, frame = cap.read()
        frame_id+=1
        t_capture=time.monotonic()
        #FrameData(frame_id=frame_id, t_capture=t_capture)
        if not ok: break
        #rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_timestamp_ms = calculate_frame_ts(t0, t_capture)
        #print(rgb)
        #print(frame_timestamp_ms)

        detect = (frame_id % DETECT_EVERY_N == 0)
        if detect:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_detections = make_detections(detector, rgb, frame_timestamp_ms)
            #print(raw_detections)
            #frame_detections = capture_detections(raw_detections)
            capture_detections(raw_detections, frame_detections)


        encode_needed = HTTP_SERVER and framebuf.should_encode(2.0)
        need_overlay = CV_SHOW or encode_needed

        if need_overlay:
            draw_labels(frame, frame_detections)

        if encode_needed:
            preview = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
            encode_frame(preview, framebuf.update)

        if CV_SHOW:
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) == 27: break

if __name__ == "__main__":
    log.info("Creating ObjectDetector (model_path=%s)", model_path)
    with ObjectDetector.create_from_options(options) as detector:
        log.info("ObjectDetector created OK")
        cap = cv2.VideoCapture(0)
        log.error("Camera ok")
        try:
            main(detector, cap)
        finally:
            cap.release()
            cv2.destroyAllWindows()





