#/cosmo-vision/cosmo_vision/main.py

import cv2
import logging
import platform
from threading import Event, Thread
from collections import deque
from time import monotonic, sleep, perf_counter
import mediapipe as mp
import platform
from .framebuffer import FrameBuffer, Frame
from .serve_http import start_preview_server
from .perf import Perf
from .detect_worker import calculate_frame_ts, run_detection_consumer
from typing import Callable, Optional
import numpy as np



### --------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vision")
platf = platform.system()



# def latest_consumer(store: FrameBuffer, stop: Event):
#     last = 0
#     while not stop.is_set():
#         f, seq = store.wait_latest_frame(last, timeout=0.5)
#         if f is None:
#             continue
#         last = seq


def encode_frame(frame_bgr, publish):
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return
    publish(buf.tobytes())

# encode np array to jpeg for remote payload
def encode_jpeg(frame_bgr: np.ndarray, quality: int = 80) -> Optional[bytes]:
    if frame_bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return buf.tobytes() if ok else None


# main run for now ----
if platf == "Linux":
    from picamera2 import Picamera2


def make_camera_capture(platf):
    if platf == "Linux":
        cap = Picamera2()
        cfg = cap.create_video_configuration(
            main={"size": (640, 360), "format": "BGR888"},
            raw=None,
            #controls={"FrameDurationLimits": (100000, 100000)}  # 10 fps
            controls={"FrameDurationLimits": (33333, 40000)}  # allow 25–30 fps range
        )
        cap.configure(cfg)
        cap.start()

        def read_frame():
            return cap.capture_array()   # returns an BGR array
            

        def close():
            cap.stop()

        return cap, read_frame, close

    else:
        cap = cv2.VideoCapture(0)

        def read_frame():
            ok, frame = cap.read()       # returns BGR frame
            if not ok:
                raise RuntimeError("Failed to read from camera")
            return frame

        def close():
            cap.release()

        return cap, read_frame, close



if platf == "Linux":
    host = "0.0.0.0"
else:
    host = "127.0.0.1"
port = 8000

HTTP_SERVER = False


def frame_producer(store: FrameBuffer, platf, stop: Event):
    frame_id = 0
    perf = Perf()
    t0 = monotonic()
    cap, read_frame, close = make_camera_capture(platf)

    try:
        while not stop.is_set():
            t_loop0 = perf_counter()
            frame_id += 1

            frame = read_frame()
            t_cap1 = perf_counter()

            frame_ts_ms = calculate_frame_ts(t0, monotonic())

            # Always encode (remote needs it)
            t_enc0 = perf_counter()
            jpg = encode_jpeg(frame, quality=80)
            perf.add("encode", perf_counter() - t_enc0)

            t_pub0 = perf_counter()
            store.publish_frame(
                Frame(
                    framed_id=frame_id,
                    capture_time=frame_ts_ms,
                    capture_pc=t_cap1,
                    latest_frame=frame,
                    jpg_bytes=jpg,
                )
            )
            perf.add("publish", perf_counter() - t_pub0)

            perf.n_frames += 1
            perf.add("loop", perf_counter() - t_loop0)
            perf.maybe_log(frame_id)
    finally:
        close()


threaded_run = True
OBJECT_DETECTION = False


def main():
    store = FrameBuffer()
    stop = Event()


    if HTTP_SERVER:
        start_preview_server(framebuf=store, host=host, port=port)

    if threaded_run:

        tprod = Thread(
            target=frame_producer,
            args=(store, platf, stop),
            daemon=False
        )
        # tcons_dummy = Thread(
        #     target=latest_consumer,
        #     args=(store, stop),
        #     daemon=True
        # )

        if OBJECT_DETECTION:
            tcons_odap = Thread(target=run_detection_consumer, args=(store, stop, platf), daemon=True)


        tprod.start()
        #tcons_dummy.start()
        
        if OBJECT_DETECTION:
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



if __name__ == "__main__":
    main()
    



# 3 frames get captured as array
# latest frame is captured as well

# object detection defaults to remote
# detector is always on when on
# inside detector if remote is on 