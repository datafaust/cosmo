#/cosmo-vision/cosmo_vision/main.py

import cv2
import logging
import platform
from threading import Event, Thread
from collections import deque
from time import monotonic, sleep, perf_counter
import mediapipe as mp
from .framebuffer import FrameBuffer, Frame
from .serve_http import start_preview_server
from .hud import HudPoller
from .perf import Perf
from .object_detection_worker import calculate_frame_ts, run_detection_consumer
from typing import Callable, Optional
import numpy as np
from .utilities import encode_jpeg, env_bool, env_float, env_int, env_str
from .face_detection_worker import FaceClient, run_face_detection_consumer
import paho.mqtt.client as mqtt
from dotenv import load_dotenv
import os
import json
import argparse


threaded_run = True
OBJECT_DETECTION = False
FACE_DETECTION = True

### --------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vision")
platf = platform.system()

if platf == "Linux":
    host = "0.0.0.0"
else:
    host = "127.0.0.1"
port = 8000




# def latest_consumer(store: FrameBuffer, stop: Event):
#     last = 0
#     while not stop.is_set():
#         f, seq = store.wait_latest_frame(last, timeout=0.5)
#         if f is None:
#             continue
#         last = seq

# ---------------- MQTT helpers ----------------


from typing import Optional, Dict, Any, Tuple
import threading

class MqttPublisher:
    def __init__(self, client: mqtt.Client, topics: Dict[str, str], publish_interval_s: float = 0.0):
        self.client = client
        self.topics = topics
        self.publish_interval_s = float(publish_interval_s or 0.0)

        # optional: throttle state (use later if you want)
        self._lock = threading.Lock()
        self._last_pub: Dict[str, float] = {}

    @classmethod
    def from_env(cls) -> "MqttPublisher":
        host = env_str("MQTT_HOST", "127.0.0.1")
        port = env_int("MQTT_PORT", 1883)
        user = env_str("MQTT_USERNAME", "")
        pw = env_str("MQTT_PASSWORD", "")

        topics = {
            "face_ident": env_str("MQTT_TOPIC_FACE_IDENTIFIED", "cosmo/vision/face_identified"),
            "face_lost": env_str("MQTT_TOPIC_FACE_LOST", "cosmo/vision/face_lost"),
            "obj_dets": env_str("MQTT_TOPIC_OBJECT_DETECTIONS", "cosmo/vision/object_detections"),
            "vision_mode": env_str("MQTT_TOPIC_VISION_MODE", "cosmo/vision/mode"),
        }
        publish_interval = env_float("PUBLISH_INTERVAL_SECONDS", 0.0)

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="cosmo-vision")
        if user:
            client.username_pw_set(user, pw)

        client.connect(host, port, keepalive=30)
        client.loop_start()

        print(f"[MQTT] connected {host}:{port} topics={topics}")
        return cls(client=client, topics=topics, publish_interval_s=publish_interval)

    def publish(self, topic: str, payload: Dict[str, Any]) -> None:
        # topic can be an actual topic string OR a key like "face_ident"
        t = self.topics.get(topic, topic)
        try:
            self.client.publish(t, json.dumps(payload), qos=0, retain=False)
        except Exception:
            # keep it minimal: swallow publish errors so vision loop stays alive
            pass

    def close(self) -> None:
        try:
            self.client.loop_stop()
        except Exception:
            pass
        try:
            self.client.disconnect()
        except Exception:
            pass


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






def frame_producer(
    store: FrameBuffer,
    platf,
    stop: Event,
    camera_rgb_to_bgr: bool = True,
    vision_http_server: bool = True,
    vision_preview_overlay: bool = True,
    vision_preview_overlay_in_worker: bool = True,
    vision_preview_quality: int = 75,
    vision_obj_stale_s: float = 1.5,
):
    frame_id = 0
    perf = Perf()
    t0 = monotonic()
    cap, read_frame, close = make_camera_capture(platf)

    try:
        while not stop.is_set():
            t_loop0 = perf_counter()
            frame_id += 1

            frame = read_frame()
            # Some camera stacks can yield RGB even when BGR was requested.
            # Enabled by default for color correctness, but still configurable.
            if platf == "Linux" and camera_rgb_to_bgr:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            t_cap1 = perf_counter()

            frame_ts_ms = calculate_frame_ts(t0, monotonic())

            # Always encode (remote needs it)
            t_enc0 = perf_counter()
            jpg = encode_jpeg(frame, quality=80)
            perf.add("encode", perf_counter() - t_enc0)

            seq = store.publish_frame(
                Frame(
                    framed_id=frame_id,
                    capture_time=frame_ts_ms,
                    capture_pc=t_cap1,
                    latest_frame=frame,
                    jpg_bytes=jpg,
                )
            )

            # ---- Preview output: ONLY build overlay jpeg when preview is active ----
            if vision_http_server and store.should_encode(idle_seconds=2.0):
                out_jpg = jpg  # default: raw
                dets, det_ts = store.get_detections()
                det_age = (monotonic() - det_ts) if det_ts else 999.0
                det_fresh = bool(dets) and det_age <= vision_obj_stale_s

                if vision_preview_overlay and not vision_preview_overlay_in_worker and det_fresh:
                    annotated = frame.copy()
                    from .object_detection_worker import draw_labels  # minimal reuse of existing drawer
                    draw_labels(annotated, dets)
                    overlay_jpg = encode_jpeg(annotated, quality=vision_preview_quality)
                    if overlay_jpg:
                        out_jpg = overlay_jpg

                if not (vision_preview_overlay and vision_preview_overlay_in_worker and det_fresh):
                    store.update_jpeg(out_jpg, src_frame_seq=seq)
            
    finally:
        close()





def main():
    load_dotenv("config.env", override=False)

    ap = argparse.ArgumentParser()

    # argument reading with env defaults ---------
    default_http = env_bool("VISION_HTTP_SERVER", True)
    ap.add_argument("--httpserver", action=argparse.BooleanOptionalAction, default=default_http)

    default_vision_preview_overlay = env_bool("VISION_PREVIEW_OVERLAY", True)
    ap.add_argument("--vision-preview-overlay", action=argparse.BooleanOptionalAction, default=default_vision_preview_overlay)

    default_vision_preview_overlay_worker = env_bool("VISION_PREVIEW_OVERLAY_IN_WORKER", True)
    ap.add_argument("--vision-preview-overlay-in-worker", action=argparse.BooleanOptionalAction, default=default_vision_preview_overlay_worker) 

    default_vision_preview_quality = env_int("VISION_PREVIEW_QUALITY", 75)
    ap.add_argument("--vision-preview-quality", type=int, default=default_vision_preview_quality)

    default_vision_obj_stale_s = env_float("VISION_OBJ_STALE_S", 1.5)
    ap.add_argument("--vision-obj-stale-s", type=float, default=default_vision_obj_stale_s)

    args = ap.parse_args()

    vision_http_server = args.httpserver
    vision_preview_overlay = args.vision_preview_overlay
    vision_preview_overlay_in_worker = args.vision_preview_overlay_in_worker
    vision_preview_quality = args.vision_preview_quality
    vision_obj_stale_s = args.vision_obj_stale_s

    # --------- Initialization ---------
    store = FrameBuffer()
    stop = Event()

    publisher = MqttPublisher.from_env()
    face_client = FaceClient(identify_url="http://10.2.1.137:8008/identify", threshold=0.40, timeout=(0.6, 1.2))
    identify_period_s = env_float("IDENTIFY_PERIOD_S", 1.0)
    camera_rgb_to_bgr = env_bool("PICAMERA_RGB_TO_BGR", True)
    hud_enable = env_bool("HUD_ENABLE", True)
    hud_url = env_str("HUD_URL", "http://127.0.0.1:8090/hud/lines")
    hud_hz = env_float("HUD_HZ", 5.0)
    hud_max_lines = env_int("HUD_MAX_LINES", 12)
    hud_poller = None


    if vision_http_server:
        if hud_enable:
            hud_poller = HudPoller(url=hud_url, hz=max(0.5, hud_hz), max_lines=hud_max_lines)
            hud_poller.start()
        start_preview_server(framebuf=store, host=host, port=port, hud_poller=hud_poller, hud_quality=vision_preview_quality)

    if threaded_run:

        tprod = Thread(
            target=frame_producer,
            args=(
                store,
                platf,
                stop,
                camera_rgb_to_bgr,
                vision_http_server,
                vision_preview_overlay,
                vision_preview_overlay_in_worker,
                vision_preview_quality,
                vision_obj_stale_s,
            ),
            daemon=False
        )
        # tcons_dummy = Thread(
        #     target=latest_consumer,
        #     args=(store, stop),
        #     daemon=True
        # )

        if OBJECT_DETECTION:
            tcons_odap = Thread(
                target=run_detection_consumer,
                args=(store, stop, platf),
                kwargs={"http_preview": vision_http_server and vision_preview_overlay, "preview_quality": vision_preview_quality},
                daemon=True
            )

        if FACE_DETECTION:
            tcons_face = Thread(
                target=run_face_detection_consumer,
                args=(store, face_client, stop, publisher.publish),
                kwargs={
                    "http_preview": vision_http_server and vision_preview_overlay and vision_preview_overlay_in_worker,
                    "preview_quality": vision_preview_quality,
                    "identify_period_s": identify_period_s,
                },
                daemon=True,
            )

        tprod.start()
        #tcons_dummy.start()
        
        if OBJECT_DETECTION:
            tcons_odap.start()

        if FACE_DETECTION:
            tcons_face.start()

        try:
            while tprod.is_alive():
                tprod.join(timeout=1.0)
        except KeyboardInterrupt:
            print("Stopping...")
            stop.set()
            tprod.join()
        finally:
            if hud_poller is not None:
                hud_poller.stop()

        sleep(1.0)

    else:
        start_preview_server(store, host, port, hud_poller=hud_poller, hud_quality=vision_preview_quality).serve_forever()



if __name__ == "__main__":
    main()
    



# 3 frames get captured as array
# latest frame is captured as well

# object detection defaults to remote
# detector is always on when on
# inside detector if remote is on 
