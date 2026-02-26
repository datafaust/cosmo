#/cosmo-vision/cosmo_vision/main.py

import cv2
import logging
import platform
from threading import Event, Thread
from time import monotonic, sleep, perf_counter
from .framebuffer import FrameBuffer, Frame
from .serve_http import start_preview_server
from .hud import HudPoller
from .perf import Perf
from .object_detection_worker import calculate_frame_ts, run_detection_consumer
from typing import Dict, Any, Optional
from .utilities import PerfCounters, draw_labels, encode_jpeg, env_bool, env_float, env_int, env_str
from .face_detection_worker import FaceClient, run_face_detection_consumer
from dotenv import load_dotenv
import argparse
from .mqttbus import MqttBus
from .modestate import ModeState, VisionMode
from .tracking import TrackSupervisor
import threading


threaded_run = True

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
    vision_preview_quality: int = 75,
    vision_obj_stale_s: float = 1.5,
    vision_overlay_hz: float = 6.0,
    counters: Optional[PerfCounters] = None,
):
    log.info("frame producer thread start name=%s tid=%s", threading.current_thread().name, threading.get_native_id())
    frame_id = 0
    perf = Perf()
    t0 = monotonic()
    cap, read_frame, close = make_camera_capture(platf)
    overlay_period_s = (1.0 / float(vision_overlay_hz)) if vision_overlay_hz > 0 else 0.0
    last_overlay_t = 0.0
    last_overlay_jpg = None

    try:
        while not stop.is_set():
            t_loop0 = perf_counter()
            frame_id += 1

            frame = read_frame()
            if counters is not None:
                counters.inc("frames_captured")
            # Some camera stacks can yield RGB even when BGR was requested.
            # Enabled by default for color correctness, but still configurable.
            #if platf == "Linux" and camera_rgb_to_bgr:
            #    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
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
                if store.watchers > 0:
                    face_dets, face_ts = store.get_face_detections()
                    obj_dets, obj_ts = store.get_object_detections()

                    face_age = (monotonic() - face_ts) if face_ts else 999.0
                    obj_age = (monotonic() - obj_ts) if obj_ts else 999.0
                    face_fresh = bool(face_dets) and face_age <= vision_obj_stale_s
                    obj_fresh = bool(obj_dets) and obj_age <= vision_obj_stale_s
                    any_fresh = face_fresh or obj_fresh

                    if vision_preview_overlay and any_fresh:
                        now = monotonic()
                        should_update = (
                            last_overlay_jpg is None
                            or overlay_period_s <= 0.0
                            or (now - last_overlay_t) >= overlay_period_s
                        )
                        if should_update:
                            annotated = frame.copy()
                            if face_fresh:
                                draw_labels(annotated, face_dets)
                            if obj_fresh:
                                draw_labels(annotated, obj_dets)
                            overlay_jpg = encode_jpeg(annotated, quality=vision_preview_quality)
                            if overlay_jpg:
                                last_overlay_jpg = overlay_jpg
                                last_overlay_t = now
                        if last_overlay_jpg:
                            out_jpg = last_overlay_jpg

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

    default_vision_preview_quality = env_int("VISION_PREVIEW_QUALITY", 75)
    ap.add_argument("--vision-preview-quality", type=int, default=default_vision_preview_quality)

    default_vision_obj_stale_s = env_float("VISION_OBJ_STALE_S", 1.5)
    ap.add_argument("--vision-obj-stale-s", type=float, default=default_vision_obj_stale_s)

    default_vision_overlay_hz = env_float("VISION_OVERLAY_HZ", 6.0)
    ap.add_argument("--vision-overlay-hz", type=float, default=default_vision_overlay_hz)

    default_face_detection = env_bool("VISION_FACE_DETECTION", True)
    ap.add_argument("--face-detection", action=argparse.BooleanOptionalAction, default=default_face_detection)

    default_object_detection = env_bool("VISION_OBJECT_DETECTION", True)
    ap.add_argument("--object-detection", action=argparse.BooleanOptionalAction, default=default_object_detection)

    args = ap.parse_args()

    vision_http_server = args.httpserver
    vision_preview_overlay = args.vision_preview_overlay
    vision_preview_quality = args.vision_preview_quality
    vision_obj_stale_s = args.vision_obj_stale_s
    vision_overlay_hz = args.vision_overlay_hz
    default_face_on = args.face_detection
    default_object_on = args.object_detection

    # --------- Initialization ---------
    store = FrameBuffer()
    stop = Event()

    bus = MqttBus.from_env()
    face_client = FaceClient(identify_url="http://10.2.1.137:8008/identify", threshold=0.40, timeout=(0.6, 1.2))
    identify_period_s = env_float("IDENTIFY_PERIOD_S", 1.0)
    camera_rgb_to_bgr = env_bool("PICAMERA_RGB_TO_BGR", True)
    hud_enable = env_bool("HUD_ENABLE", True)
    hud_url = env_str("HUD_URL", "http://127.0.0.1:8090/hud/lines")
    hud_hz = env_float("HUD_HZ", 5.0)
    hud_max_lines = env_int("HUD_MAX_LINES", 12)
    track_acquire_timeout_s = env_float("VISION_TRACK_ACQUIRE_TIMEOUT_S", 10.0)
    tracker_kind = env_str("TRACKER_KIND", "MOSSE")
    tracker_reinit_s = env_float("TRACKER_REINIT_S", 0.0)
    track_status_hz = env_float("TRACK_STATUS_HZ", 5.0)
    track_update_hz = env_float("TRACK_UPDATE_HZ", 15.0)
    track_status_debug = env_bool("TRACK_STATUS_DEBUG", False)
    track_search_timeout_s = env_float("TRACK_SEARCH_TIMEOUT_S", 10.0)
    track_control_hz = env_float("TRACK_CONTROL_HZ", 12.0)
    track_v_max = env_float("TRACK_V_MAX", 0.12)
    track_w_max = env_float("TRACK_W_MAX", 0.6)
    track_center_deadband = env_float("TRACK_CENTER_DEADBAND", 0.08)
    track_bbox_h_target = env_float("TRACK_BBOX_H_TARGET", 160.0)
    track_ema_alpha = env_float("TRACK_EMA_ALPHA", 0.4)
    track_uart_enable = env_bool("TRACK_UART_ENABLE", True)
    track_uart_port = env_str("TRACK_UART_PORT", "/dev/serial0")
    track_uart_baud = env_int("TRACK_UART_BAUD", 115200)
    track_uart_hz = env_float("TRACK_UART_HZ", 12.0)
    track_uart_read_timeout_s = env_float("TRACK_UART_READ_TIMEOUT_S", 0.05)
    track_uart_write_timeout_s = env_float("TRACK_UART_WRITE_TIMEOUT_S", 0.2)
    perf_counters_enable = env_bool("VISION_PERF_COUNTERS", True)
    counters = PerfCounters() if perf_counters_enable else None
    log.info(
        "track config kind=%s update_hz=%.2f status_hz=%.2f status_debug=%s reinit_s=%.2f search_timeout_s=%.2f "
        "control_hz=%.2f v_max=%.2f w_max=%.2f center_deadband=%.3f bbox_h_target=%.1f ema_alpha=%.2f",
        tracker_kind,
        track_update_hz,
        track_status_hz,
        track_status_debug,
        tracker_reinit_s,
        track_search_timeout_s,
        track_control_hz,
        track_v_max,
        track_w_max,
        track_center_deadband,
        track_bbox_h_target,
        track_ema_alpha,
    )
    log.info(
        "track uart enable=%s port=%s baud=%d hz=%.2f read_timeout_s=%.2f write_timeout_s=%.2f",
        track_uart_enable,
        track_uart_port,
        track_uart_baud,
        track_uart_hz,
        track_uart_read_timeout_s,
        track_uart_write_timeout_s,
    )
    hud_poller = None
    mode_state = ModeState(
        VisionMode(
            enabled=(default_face_on or default_object_on),
            mode=("search" if default_object_on else "face" if default_face_on else "idle"),
        )
    )
    face_enable = threading.Event()
    obj_enable = threading.Event()
    (face_enable.set() if default_face_on else face_enable.clear())
    (obj_enable.set() if default_object_on else obj_enable.clear())
    track_supervisor = TrackSupervisor(
        store=store,
        bus=bus,
        stop=stop,
        face_enable=face_enable,
        obj_enable=obj_enable,
        tracker_kind=tracker_kind,
        tracker_reinit_s=tracker_reinit_s,
        track_status_hz=track_status_hz,
        search_timeout_s=track_search_timeout_s,
        track_update_hz=track_update_hz,
        track_status_debug=track_status_debug,
        track_control_hz=track_control_hz,
        track_v_max=track_v_max,
        track_w_max=track_w_max,
        track_center_deadband=track_center_deadband,
        track_bbox_h_target=track_bbox_h_target,
        track_ema_alpha=track_ema_alpha,
        track_uart_enable=track_uart_enable,
        track_uart_port=track_uart_port,
        track_uart_baud=track_uart_baud,
        track_uart_hz=track_uart_hz,
        track_uart_read_timeout_s=track_uart_read_timeout_s,
        track_uart_write_timeout_s=track_uart_write_timeout_s,
        counters=counters,
    )

    def perf_counter_logger():
        if counters is None:
            return
        last = monotonic()
        while not stop.is_set():
            if stop.wait(1.0):
                break
            now = monotonic()
            dt = max(0.001, now - last)
            last = now
            snap = counters.snapshot_and_reset()
            frames = int(snap.get("frames_captured", 0))
            tracker_updates = int(snap.get("tracker_updates", 0))
            track_publishes = int(snap.get("track_publishes", 0))
            od_calls = int(snap.get("od_calls", 0))
            face_calls = int(snap.get("face_calls", 0))
            track_update_s = float(snap.get("track_update_s", 0.0))
            track_wait_s = float(snap.get("track_wait_s", 0.0))
            avg_track_ms = (track_update_s / tracker_updates) * 1000.0 if tracker_updates else 0.0
            avg_wait_ms = (track_wait_s / tracker_updates) * 1000.0 if tracker_updates else 0.0
            log.info(
                "perf counters dt=%.2fs frames=%d tracker_updates=%d track_update_ms=%.2f track_wait_ms=%.2f "
                "od_calls=%d face_calls=%d track_publishes=%d",
                dt,
                frames,
                tracker_updates,
                avg_track_ms,
                avg_wait_ms,
                od_calls,
                face_calls,
                track_publishes,
            )

    def handle_mode_message(p: Dict[str, Any]):
        m = mode_state.update_from_payload(p)
        mode = m.mode.lower()
        track_on = m.enabled and (mode == "track")
        obj_on = bool(p.get("object_detection", m.enabled and (mode == "search")))
        if "face_detection" in p:
            face_on = bool(p.get("face_detection"))
        else:
            face_on = face_enable.is_set()
        if track_on:
            obj_on = True
            face_on = True
        (obj_enable.set() if obj_on else obj_enable.clear())
        (face_enable.set() if face_on else face_enable.clear())
        if mode == "track":
            if m.enabled:
                target = (p.get("target") or "").strip()
                if target:
                    track_supervisor.start_tracking(target, timeout_s=track_acquire_timeout_s)
                else:
                    log.warning("track mode enabled without target")
            else:
                track_supervisor.stop_tracking()
        else:
            track_supervisor.stop_tracking()
        log.info("mode=%s enabled=%s face=%s object=%s", m.mode, m.enabled, face_on, obj_on)

    bus.subscribe("vision_mode", handle_mode_message)

    perf_logger_thread = None
    if counters is not None:
        perf_logger_thread = Thread(
            target=perf_counter_logger,
            daemon=True,
        )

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
                vision_preview_quality,
                vision_obj_stale_s,
                vision_overlay_hz,
                counters,
            ),
            daemon=False
        )
        # tcons_dummy = Thread(
        #     target=latest_consumer,
        #     args=(store, stop),
        #     daemon=True
        # )

        tcons_odap = Thread(
            target=run_detection_consumer,
            args=(store, stop, platf),
            kwargs={
                "enabled_fn": obj_enable.is_set,
                "counters": counters,
            },
            daemon=True,
        )

        tcons_face = Thread(
            target=run_face_detection_consumer,
            args=(store, face_client, stop, bus.publish),
            kwargs={
                "identify_period_s": identify_period_s,
                "enabled_fn": face_enable.is_set,
                "counters": counters,
            },
            daemon=True,
        )
        t_track_supervisor = Thread(
            target=track_supervisor.run,
            daemon=True,
        )

        tprod.start()
        #tcons_dummy.start()
        
        if perf_logger_thread is not None:
            perf_logger_thread.start()
        tcons_odap.start()
        tcons_face.start()
        t_track_supervisor.start()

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
            bus.close()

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
