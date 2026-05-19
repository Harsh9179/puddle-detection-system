"""
frame_saver.py — Non-blocking async image saver (Consumer thread)
Uses Producer-Consumer queue pattern so inference loop is NEVER blocked.

File naming: YYYYMMDD_HHMMSSMMM_Size(PIXELVALUE)_Size(PIXELVALUE)..._cameraIP_inputSIZE.jpg
  → Har puddle ka apna Size(pixel) part hoga — 4 puddles = 4 parts
  → Same category ke bhi alag alag listed honge (koi grouping nahi)
  → Size  = small / medium / large
  → PIXELVALUE = us puddle ka bounding box area in px² (width × height)
  → cameraIP   = RTSP IP ya "file"
  → inputSIZE  = inference resolution jis pe model run hua (e.g. 640, 1024)

Example — 4 puddles (2 small, 1 medium, 1 large), camera 192.168.1.5, input 640:
  20250327_143022456_small(8200)(0.72)_small(12400)(0.65)_medium(34000)(0.81)_large(78000)(0.91)_192-168-1-5_640.jpg

Folder: outputs/YYYY-MM-DD/
"""

import cv2
import logging
import queue
import threading
from datetime import datetime
from pathlib import Path

log = logging.getLogger("FrameSaver")


class FrameSaver:
    """
    Runs in a background daemon thread.
    Main loop (producer) puts items into queue.
    This consumer saves them to disk without blocking inference.
    """

    def __init__(self, config, save_queue: queue.Queue):
        self.config   = config
        self.queue    = save_queue
        self.base_dir = Path(config.OUTPUT_BASE_DIR)
        self._stop_event = threading.Event()

    # -----------------------------------------
    # Consumer Loop (runs in daemon thread)
    # -----------------------------------------
    def run(self):
        log.info("💾 FrameSaver thread started.")
        while not self._stop_event.is_set():
            try:
                item = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception as e:
                log.error(f"FrameSaver queue error: {e}")
                continue

            if item is None:
                log.info("💾 FrameSaver received shutdown signal.")
                self.queue.task_done()
                break

            try:
                self._save(item)
            except Exception as e:
                log.error(f"Save failed: {e}")
            finally:
                self.queue.task_done()

        log.info("💾 FrameSaver thread stopped.")

    def stop(self):
        """Graceful stop."""
        self._stop_event.set()

    # -----------------------------------------
    # Save Logic
    # -----------------------------------------
    def _save(self, item: dict):
        frame        = item["frame"]
        detections   = item["detections"]
        ts: datetime = item["timestamp"]
        camera_ip    = item.get("camera_ip", "unknown")
        # input_size: puddle_detector.py ke main loop mein item mein inject hota hai
        input_size   = item.get("input_size", self.config.INPUT_RESOLUTION)

        # -- Date-wise folder --
        date_str = ts.strftime("%Y-%m-%d")
        folder   = self.base_dir / date_str
        folder.mkdir(parents=True, exist_ok=True)

        # -- Filename ----------------------------------------------------------
        # Format: YYYYMMDD_HHMMSSMMM_Size(px)_Size(px)..._IP_inputsize.jpg
        #
        # Time: YYYYMMDD_HHMMSS + milliseconds (3 digits)
        time_str = ts.strftime("%Y%m%d_%H%M%S") + f"{ts.microsecond // 1000:03d}"

        # Har puddle: "small(8200)", "medium(34000)", etc. — sorted small to large
        puddle_parts = self._build_puddle_parts(detections)
        puddle_str   = "_".join(puddle_parts) if puddle_parts else "nodetection"

        # IP safe: dots→dashes, colons/slashes remove
        ip_safe = camera_ip.replace(".", "-").replace(":", "").replace("/", "")

        filename  = f"{time_str}_{puddle_str}_{ip_safe}_{input_size}.jpg"
        save_path = folder / filename

        success = cv2.imwrite(str(save_path), frame)
        if success:
            log.info(f"Saved: {save_path.name}")
        else:
            log.error(f"Failed to write: {save_path}")

    # -----------------------------------------
    # Build per-puddle "Size(pixelvalue)" parts
    #
    # Har detection = ek alag entry in filename.
    # 4 puddles = 4 parts.
    # Same size category ke bhi alag listed honge.
    # Sorting: small -> medium -> large, same size mein area ascending.
    # -----------------------------------------
    def _build_puddle_parts(self, detections: list) -> list:
        """
        Har detection ke liye "label(area)" string banao.

        Input example:
          [
            {"size_label": "small",  "area": 8200},
            {"size_label": "large",  "area": 78000},
            {"size_label": "small",  "area": 12400},
            {"size_label": "medium", "area": 34000},
          ]

        Output:
          ["small(8200)", "small(12400)", "medium(34000)", "large(78000)"]
        """
        SIZE_ORDER = {"small": 0, "medium": 1, "large": 2}
        sorted_dets = sorted(
            detections,
            key=lambda d: (SIZE_ORDER.get(d["size_label"], 99), d["area"])
        )
        return [f"{d['size_label']}({d['area']})({d['confidence']:.2f})" for d in sorted_dets]