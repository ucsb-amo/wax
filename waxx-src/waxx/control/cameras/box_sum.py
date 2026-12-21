"""Box sum of an auxiliary camera's frame, back in the kernel during the shot.

The beacon server sums the box on the raw frame (GET_VIEW, numbers only: no pixels are sent). A host thread holds the
next-frame request open, so the number is here as soon as the server has it. Read-only: the camera's settings and its
trigger belong to the run's own camera_stream.

    prepare: self.x_cam = camera_stream(self, cameras.x_basler, 'img_x', mode='triggered', exposure_time=T, gain=0., roi=ROI)
             self.box = BoxSum(self, cameras.x_basler.serial_no, ROI, T)     # T: the frame's own exposure_time
    run:     self.box.start(); self.core.break_realtime()                    # after init_kernel()
    shot:    self.box.expect()            # at the cursor of the trigger
             self.x_cam.trigger(j)
             v = self.box.read(60.e-3)    # blocks (no RTIO events); < 0: no frame in time
             delay(80.e-3)                # longer than the timeout
    analyze: self.box.close()

Measured on the x Basler, 8 ms exposure: 16.4 ms from the trigger to the number in the kernel (max 18.9 ms).
"""
import collections, threading, time
from artiq.experiment import kernel, rpc, TFloat
from artiq.language.core import now_mu
from beacon.camera.stream import CameraStream
from waxx.control.cameras.camera_stream_client import shared_camera_directory


class BoxSum:
    kernel_invariants = {"core"}

    def __init__(self, expt, serial, roi, exposure_time):
        self.core = expt.core
        self.serial, self.roi, self.exposure = str(serial), [int(v) for v in roi], float(exposure_time)
        self._cv = threading.Condition()
        self._frames = collections.deque(maxlen=16)      # (t_mono, seq, sum, peak, n_saturated, exposure)
        self._edges = collections.deque()
        self._stop = threading.Event()
        self._thread = None
        self.last = None
        self.errors = []

    # host
    @rpc
    def start(self):
        if self._thread is None:
            self._stream = CameraStream(self.serial, label="box_sum", directory=shared_camera_directory())
            if not self._stream.supports("GET_VIEW"):
                raise RuntimeError(f"{self._stream.server_id} has no GET_VIEW: update and restart the camera server")
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    def _work(self):
        view = {"rev": 1, "picture": None, "numbers": {"roi": self.roi, "sat_in_box": True, "sat_bar": True}}
        after, inst = 0, None
        while not self._stop.is_set():
            try:
                got = self._stream.view(view, after, timeout=0.5)
            except Exception as e:
                self.errors.append(repr(e)); time.sleep(0.05); continue
            if got is None:
                continue
            h, v, _ = got
            if h["instance"] != inst:
                inst = h["instance"]
            after = int(h["seq"])
            n, s = v["numbers"], h.get("settings") or {}
            if str(s.get("trigger_mode")) != "On" or n is None:
                continue
            with self._cv:
                self._frames.append((h["t_mono"], after, n["count"], n["peak"], n["n_saturated"], s.get("exposure_time")))
                self._cv.notify_all()

    @rpc(flags={"async"})
    def _expect(self, slack_mu):
        self._edges.append(time.monotonic() + self.core.mu_to_seconds(slack_mu))

    def _read(self, timeout) -> TFloat:
        self.last = None
        if not self._edges:
            return -1.
        t_edge = self._edges.pop(); self._edges.clear()
        deadline = t_edge + timeout
        ok = lambda f: f[0] > t_edge + self.exposure and abs(f[5] - self.exposure) < 0.02 * self.exposure
        with self._cv:
            while True:
                f = next((f for f in self._frames if ok(f)), None)      # the first frame after this edge, never an older one
                if f is not None:
                    self.last = f
                    return float(f[2])
                left = deadline - time.monotonic()
                if left <= 0:
                    return -1.
                self._cv.wait(left)

    def _peak(self) -> TFloat:
        return -1. if self.last is None else float(self.last[3])

    def _seq(self) -> TFloat:
        return -1. if self.last is None else float(self.last[1])

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.); self._stream.close()
        if self.errors:
            print(f"[box_sum] {len(self.errors)} request errors, first: {self.errors[0]}")

    # kernel
    @kernel
    def expect(self):
        self._expect(now_mu() - self.core.get_rtio_counter_mu())

    @kernel
    def read(self, timeout) -> TFloat:
        return self._read(timeout)
