"""
camera_source.py — Unified camera input with auto-reconnect
Supports: RTSP | Video File

FIXES:
- RTSP: grab()+retrieve() use karo cap.read() ki jagah
  → read() internally buffer se uthata hai (stale frames)
  → grab() ek fresh frame capture karta hai, retrieve() decode karta hai
  → Result: real-time frames, no lag buildup
"""

import cv2
import time
import logging

log = logging.getLogger("CameraSource")


class CameraSource:
    """
    Single interface for RTSP and video file input.
    Auto-reconnects on failure — no manual restart needed.

    RTSP lag fix:
      cap.read()     = grab + decode from internal buffer (stale!)
      cap.grab()     = capture fresh frame from stream
      cap.retrieve() = decode that fresh frame
    Inhe alag karne se RTSP buffer bypass hota hai.
    """

    def __init__(self, source: str, config):
        """
        Args:
            source: RTSP URL (rtsp://...) or path to a video file.
            config: Config object.
        """
        self.config   = config
        self._source  = source
        self._is_rtsp = source.lower().startswith("rtsp://")
        self._cap     = None
        self._open()

    def _open(self):
        log.info(f"Opening {'RTSP stream' if self._is_rtsp else 'video file'}: {self._source}")
        self._cap = cv2.VideoCapture(self._source)

        if not self._cap.isOpened():
            log.warning(f"Could not open source: {self._source}")
        else:
            if self._is_rtsp:
                # Buffer size 1 rakho — extra buffering avoid karo
                # grab()+retrieve() se yeh aur bhi effective hoga
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            log.info("✅ Camera source opened.")

    def read(self):
        """
        Read next frame. Returns (success, frame).

        RTSP: grab() → retrieve() pattern use karta hai.
          - grab()    : stream se ek fresh frame capture karo (fast, no decode)
          - retrieve(): captured frame ko decode karo (slow, but fresh)
          - Yeh pattern internal buffer ko bypass karta hai
          - Result: always latest frame, no stale lag

        Video file: normal read() + loop on end.
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None

        if self._is_rtsp:
            # ── RTSP: buffer flush pattern ────────────────────────
            # grab() fast hai — sirf frame capture karta hai, decode nahi
            # Baar baar grab() karne se purane frames flush ho jaate hain
            # retrieve() sirf last grabbed frame decode karta hai
            ret = self._cap.grab()
            if not ret:
                return False, None
            ret, frame = self._cap.retrieve()
        else:
            # ── Video File: normal read + loop ────────────────────
            ret, frame = self._cap.read()
            if not ret:
                log.info("📼 Video file ended — looping from start.")
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cap.read()

        return ret, frame

    def reconnect(self):
        """Auto-reconnect — called when read() fails."""
        delay = self.config.RTSP_RECONNECT_DELAY
        log.info(f"🔄 Reconnecting in {delay}s...")
        self.release()
        time.sleep(delay)
        self._open()

    def release(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()
        self._cap = None
