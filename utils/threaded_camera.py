"""Background-threaded camera capture to smooth out preview stutter.

cv2.VideoCapture.read() is blocking and, on this machine's webcam, has
been measured to take anywhere from ~60ms to 700ms+ per call (mean ~70ms,
occasional multi-hundred-ms spikes) regardless of capture format. Calling
it directly from the render loop means every hiccup freezes the entire
preview for that long. Running capture in its own thread and always
displaying the most recently grabbed frame decouples the two, so a slow
camera read no longer stalls rendering.
"""

import threading
import time

import cv2


class ThreadedCamera:
    """Continuously reads frames from a cv2.VideoCapture on a background thread."""

    def __init__(self, cap: cv2.VideoCapture, startup_timeout: float = 5.0):
        self.cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

        # Block until the first frame lands so callers never race the
        # background thread's first (often slowest) cap.read() call.
        deadline = time.time() + startup_timeout
        while self._frame is None and time.time() < deadline:
            time.sleep(0.01)

    def _update(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._ok = True
                    self._frame = frame
            # On a transient failed grab, keep serving the last good frame
            # rather than propagating a momentary driver hiccup as a total
            # camera failure to the render loop.

    def read(self):
        """Return the most recently captured frame (non-blocking).

        Returns:
            (ok, frame) tuple matching cv2.VideoCapture.read()'s shape.
            frame is a fresh copy so the caller can safely mutate it while
            the background thread keeps writing new frames.
        """
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ok, self._frame.copy()

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def get(self, prop_id):
        return self.cap.get(prop_id)

    def set(self, prop_id, value):
        return self.cap.set(prop_id, value)

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
