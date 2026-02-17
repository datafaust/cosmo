import cv2
import mediapipe as mp
import time
from dataclasses import dataclass
import logging
import platform

pf = platform.system()

if pf == "Linux":
    from picamera2 import Picamera2

#from randd.preview_server import FrameBuffer, start_preview_server

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vision")


TARGET_HZ = 10
period = 1.0 / TARGET_HZ
CV_SHOW = False


def main(cap):
    next_t = time.monotonic()

    while True:
        now = time.monotonic()

        if now < next_t:
            dt_sleep = next_t - now
            time.sleep(dt_sleep)
            continue
        if now - next_t > period:
            missed = int((now - next_t) // period)
            next_t += missed * period

        # Schedule the next tick
        next_t += period

        # now we do our work ------

        if pf == "Linux":
            frame = cap.capture_array()

        else:
            ok, frame = cap.read()
            if not ok:
                break

        if CV_SHOW:
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) == 27:
                break

if __name__ == "__main__":

    if pf == "Linux":
        cap = Picamera2()
        cap.configure(cap.create_preview_configuration(main={"size": (640, 480), "format": "BGR888"}))
        cap.start()
    else:
        cap = cv2.VideoCapture(0)

    try:
        main(cap)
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




    
    