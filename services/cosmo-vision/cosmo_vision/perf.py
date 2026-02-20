#/ cosmo-vision/cosmo_vision/perf.py

import logging
from time import perf_counter


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("perf")
LOG_EVERY_N = 30


# performance ---------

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

