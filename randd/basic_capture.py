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


class Perf:
    __slots__ = ("log_every", "t0", "t_last", "tick_id",
                 "acc", "cnt", "win_start")

    def __init__(self, log_every: int = 30):
        self.log_every = max(1, int(log_every))
        self.t0 = 0.0
        self.t_last = 0.0
        self.tick_id = 0

        # accumulated seconds per stage in current window
        self.acc = {"tick": 0.0, "sleep": 0.0}
        self.cnt = 0
        self.win_start = time.perf_counter()

    def tick_start(self):
        self.tick_id += 1
        self.cnt += 1
        t = time.perf_counter()
        self.t0 = t
        self.t_last = t

    def mark(self, name: str):
        """Call after finishing a stage to record time since last mark."""
        t = time.perf_counter()
        dt = t - self.t_last
        self.acc[name] = self.acc.get(name, 0.0) + dt
        self.t_last = t

    def add_sleep(self, dt_sleep_s: float):
        if dt_sleep_s > 0:
            self.acc["sleep"] += dt_sleep_s

    def tick_end(self):
        t = time.perf_counter()
        self.acc["tick"] += (t - self.t0)

        if self.tick_id % self.log_every != 0:
            return

        elapsed = t - self.win_start
        hz = self.cnt / elapsed if elapsed > 0 else 0.0

        def ms(x): return 1000.0 * x

        # pretty-print known stages if present
        stages = [k for k in self.acc.keys() if k not in ("tick", "sleep")]
        stage_parts = " ".join([f"{k}={ms(self.acc[k]/self.cnt):.2f}ms" for k in stages])

        log.info(
            "perf ticks=%d hz=%.2f | tick=%.2fms sleep=%.2fms %s",
            self.cnt,
            hz,
            ms(self.acc["tick"]/self.cnt),
            ms(self.acc["sleep"]/self.cnt),
            stage_parts
        )

        # reset window
        for k in list(self.acc.keys()):
            self.acc[k] = 0.0
        self.cnt = 0
        self.win_start = time.perf_counter()


def main(cap):
    next_t = time.monotonic()

    perf = Perf(log_every=30)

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
        perf.tick_start()

        # now we do our work ------

        if pf == "Linux":
            frame = cap.capture_array()

        else:
            ok, frame = cap.read()
            if not ok:
                break

        perf.mark("capture")

        if CV_SHOW:
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) == 27:
                break
        perf.tick_end()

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




    
    