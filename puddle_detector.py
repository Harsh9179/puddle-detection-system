# """
# ╔══════════════════════════════════════════════════════╗
# ║         PUDDLE DETECTION SYSTEM - Intel CPU          ║
# ║         OpenVINO · YOLO26 NMS-Free · Fully Offline   ║
# ╚══════════════════════════════════════════════════════╝

# Usage:
#     python puddle_detector.py --model best_openvino_model --source rtsp://admin:pass@192.168.80.25:554
#     python puddle_detector.py --model best_openvino_model --source video.mp4 --frame-skip 3 --conf 0.5
#     python puddle_detector.py --model best_openvino_model --source video.mp4 --no-debug   # headless

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ARCHITECTURE (3 threads):

#   Thread 1 — CameraThread   : sirf frame read karta hai (RTSP buffer flush)
#   Thread 2 — Main/Inference : YOLO inference + save logic
#   Thread 3 — DebugThread    : sirf imshow/waitKey (DEBUG=True pe)
#   Thread 4 — FrameSaver     : disk pe save (background)

#   Kyun alag threads?
#   - Camera read + RTSP reconnect main loop block karta tha
#   - imshow/waitKey GUI event loop block karta tha inference ko
#   - Ab inference pure CPU le sakta hai bina interruption ke

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FIXES IN THIS VERSION:
#   1. CameraThread  — camera alag thread mein, main loop kabhi block nahi hogi
#   2. DebugThread   — imshow/waitKey alag thread mein, inference block nahi hogi
#   3. RTSP lag fix  — grab()+retrieve() in camera_source.py
#   4. Frame skip fix — skipped frames mein sirf waitKey(1), no imshow redraw
#   5. _prev_count   — private attribute direct access hata, public property use
#   6. socket leak   — image_uploader.py mein fix (with block)
#   7. conf <= thr   — strict threshold (< tha pehle)
#   8. CPU pinning   — OpenVINO ENABLE_CPU_PINNING=YES for accuracy
# """

# import argparse
# import cv2
# import threading
# import queue
# import logging
# import re
# import time
# from datetime import datetime

# import numpy as np

# from config import Config
# from inference_engine import InferenceEngine
# from frame_saver import FrameSaver
# from camera_source import CameraSource

# # ─────────────────────────────────────────────
# # Logging Setup
# # ─────────────────────────────────────────────
# logging.basicConfig(
#     level=logging.DEBUG if Config.DEBUG else logging.INFO,
#     format="[%(asctime)s] %(levelname)s · %(message)s",
#     datefmt="%H:%M:%S",
# )
# log = logging.getLogger("PuddleDetector")


# # ─────────────────────────────────────────────
# # Extract IP from RTSP URL or return "file"
# # ─────────────────────────────────────────────
# def extract_camera_ip(source: str) -> str:
#     if source.lower().startswith("rtsp://"):
#         match = re.search(r"@([\d.]+)", source)
#         if match:
#             return match.group(1)
#         match = re.search(r"rtsp://([^:/]+)", source)
#         if match:
#             return match.group(1)
#     return "file"


# # ─────────────────────────────────────────────
# # Resize frame for debug window
# # ─────────────────────────────────────────────
# def resize_for_display(frame: np.ndarray, target_width: int) -> np.ndarray:
#     h, w = frame.shape[:2]
#     if w <= target_width:
#         return frame
#     scale = target_width / w
#     return cv2.resize(frame, (target_width, int(h * scale)), interpolation=cv2.INTER_LINEAR)


# # ─────────────────────────────────────────────
# # Draw bounding boxes + size labels
# # ─────────────────────────────────────────────
# SIZE_COLORS = {
#     "small":  (0, 255, 0),
#     "medium": (0, 165, 255),
#     "large":  (0, 0, 255),
# }

# def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
#     for det in detections:
#         x1, y1, x2, y2 = det["box"]
#         label = det["size_label"]
#         conf  = det["confidence"]
#         color = SIZE_COLORS.get(label, (255, 255, 255))
#         cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#         text = f"{label.upper()} {conf:.2f}"
#         (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
#         cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
#         cv2.putText(frame, text, (x1 + 2, y1 - 4),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
#     return frame


# # ─────────────────────────────────────────────
# # CameraThread — Dedicated camera read thread
# #
# # Kyun zaruri hai:
# #   Pehle main loop mein camera.read() call hoti thi.
# #   RTSP pe yeh kabhi kabhi block ho jaati thi (reconnect, network hiccup).
# #   Jab camera block tha, inference bhi ruk jaati thi.
# #
# # Ab:
# #   CameraThread continuously read karta rehta hai alag thread mein.
# #   latest_frame() sirf last available frame return karta hai — non-blocking.
# #   Main inference loop kabhi block nahi hogi camera ke liye.
# #
# # Queue size = CAMERA_QUEUE_SIZE (config mein):
# #   - Sirf latest frame chahiye → queue size 1-2 kaafi hai
# #   - Zyada rakha to stale frames aa sakte hain (lag wapas)
# # ─────────────────────────────────────────────
# class CameraThread:
#     """
#     Alag thread mein camera continuously read karta hai.
#     Main loop sirf latest frame uthata hai — non-blocking.
#     """

#     def __init__(self, source: str, config):
#         self._cam        = CameraSource(source, config)
#         self._config     = config
#         self._lock       = threading.Lock()
#         self._frame      = None       # latest valid frame
#         self._running    = True
#         self._thread     = threading.Thread(
#             target=self._run,
#             daemon=True,
#             name="CameraThread"
#         )
#         self._thread.start()
#         log.info("🎥 CameraThread started.")

#     def _run(self):
#         """Continuously read frames — store only latest."""
#         while self._running:
#             ret, frame = self._cam.read()
#             if ret and frame is not None:
#                 with self._lock:
#                     self._frame = frame
#             else:
#                 log.warning("⚠️  CameraThread: read failed — reconnecting...")
#                 self._cam.reconnect()

#     def latest_frame(self):
#         """
#         Latest available frame return karo.
#         Non-blocking — agar abhi tak koi frame nahi aaya to None return.
#         """
#         with self._lock:
#             return self._frame

#     def release(self):
#         self._running = False
#         self._thread.join(timeout=3)
#         self._cam.release()
#         log.info("🎥 CameraThread stopped.")


# # ─────────────────────────────────────────────
# # DebugThread — Dedicated OpenCV display thread
# #
# # Kyun zaruri hai:
# #   imshow() + waitKey() ek GUI event loop chalata hai.
# #   Agar yeh main inference thread mein ho:
# #     - waitKey(1) = minimum 1ms block (practically zyada)
# #     - Har frame ke baad GUI process hoti hai
# #     - Inference FPS drop hoti hai
# #
# # Ab:
# #   DebugThread ek separate queue se annotated frames leta hai.
# #   imshow sirf is thread mein run hoti hai.
# #   Inference thread kabhi GUI ke liye wait nahi karti.
# #
# # NOTE: OpenCV ka imshow MAIN thread mein hona chahiye kuch systems pe.
# #   Isliye DebugThread mein cv2.startWindowThread() call karo (Linux).
# #   Windows pe yeh issue nahi hota.
# #
# # PRODUCTION (DEBUG=False):
# #   DebugThread bilkul start nahi hoti — zero overhead.
# # ─────────────────────────────────────────────
# class DebugThread:
#     """
#     Alag thread mein OpenCV display chalao.
#     Inference thread ko kabhi GUI ke liye block na hone do.

#     Usage:
#         debug = DebugThread(config)
#         debug.show(annotated_frame, det_count, prev_count)
#         # ...
#         debug.stop()
#     """

#     def __init__(self, config):
#         self._config  = config
#         self._queue   = queue.Queue(maxsize=2)   # 2 se zyada mat rakho — lag avoid
#         self._running = True
#         self._quit    = False   # 'q' press detect
#         self._thread  = threading.Thread(
#             target=self._run,
#             daemon=True,
#             name="DebugThread"
#         )
#         self._thread.start()
#         log.info("🖥️  DebugThread started.")

#     def _run(self):
#         """Display loop — sirf is thread mein imshow/waitKey."""
#         # Linux pe OpenCV GUI thread initialize karo
#         try:
#             cv2.startWindowThread()
#         except Exception:
#             pass  # Windows pe yeh nahi hota — ignore

#         while self._running:
#             try:
#                 item = self._queue.get(timeout=0.1)
#             except queue.Empty:
#                 # Koi frame nahi — sirf event pump karo
#                 if cv2.waitKey(1) & 0xFF == ord("q"):
#                     self._quit = True
#                 continue

#             if item is None:
#                 break

#             frame, det_count, prev_count = item

#             # Debug overlay
#             cv2.putText(
#                 frame,
#                 f"Det: {det_count}  Prev: {prev_count}",
#                 (10, 30),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.8,
#                 (0, 255, 255),
#                 2
#             )

#             display = resize_for_display(frame, self._config.DEBUG_WINDOW_WIDTH)
#             cv2.imshow("Puddle Detector", display)

#             if cv2.waitKey(1) & 0xFF == ord("q"):
#                 self._quit = True

#             self._queue.task_done()

#         cv2.destroyAllWindows()
#         log.info("🖥️  DebugThread stopped.")

#     def show(self, frame: np.ndarray, det_count: int, prev_count: int):
#         """
#         Frame display ke liye queue mein daalo.
#         Non-blocking — agar queue full hai to skip karo (display drop OK hai).
#         """
#         try:
#             self._queue.put_nowait((frame, det_count, prev_count))
#         except queue.Full:
#             pass  # display drop — inference miss nahi hogi

#     def quit_requested(self) -> bool:
#         """User ne 'q' press kiya?"""
#         return self._quit

#     def stop(self):
#         self._running = False
#         try:
#             self._queue.put_nowait(None)
#         except queue.Full:
#             pass
#         self._thread.join(timeout=3)


# # ─────────────────────────────────────────────
# # Count-Based Peak Saver
# #
# # (Logic as-is — medium issues intentionally unchanged)
# #
# # Concept:
# #   Har puddle ko ek ID milti hai (A, B, C...) — lowest ID = "anchor"
# #   Jab tak anchor dikh raha hai, best frame track karo.
# #   Jaise hi count ghata (= anchor/lowest ID wala chala gaya):
# #     → Peak frame SAVE karo
# #     → Naya anchor = jo abhi bhi dikh rahe hain (next lowest)
# #     → Fresh best start karo current frame se
# # ─────────────────────────────────────────────
# class CountBasedSaver:

#     SIZE_ORDER = {"small": 0, "medium": 1, "large": 2}

#     def __init__(self):
#         self._prev_count = 0
#         self._best_frame = None
#         self._best_dets  = []
#         self._best_ts    = None

#     # ── Public property — private attribute directly access nahi karna ──
#     @property
#     def prev_count(self) -> int:
#         """Current prev_count value — debug display ke liye."""
#         return self._prev_count

#     def update(self, frame: np.ndarray, detections: list) -> list:
#         """
#         Har processed frame pe call karo.
#         Returns list of save-items (usually 0 or 1).
#         """
#         curr_count = len(detections)
#         save_items = []

#         if curr_count > 0:
#             if self._is_better(detections):
#                 self._best_frame = frame.copy()
#                 self._best_dets  = detections
#                 self._best_ts    = datetime.now()

#             if curr_count < self._prev_count and self._best_frame is not None:
#                 save_items.append(self._make_item())
#                 self._best_frame = frame.copy()
#                 self._best_dets  = detections
#                 self._best_ts    = datetime.now()

#         else:
#             if self._prev_count > 0 and self._best_frame is not None:
#                 save_items.append(self._make_item())
#                 self._reset()

#         self._prev_count = curr_count
#         return save_items

#     def flush(self) -> list:
#         """Shutdown pe bachi hui frame save karo."""
#         if self._best_frame is not None and self._best_dets:
#             return [self._make_item()]
#         return []

#     # ── Helpers ───────────────────────────────
#     def _is_better(self, detections: list) -> bool:
#         if self._best_frame is None:
#             return True
#         curr = len(detections)
#         best = len(self._best_dets)
#         if curr > best:
#             return True
#         if curr == best:
#             return self._max_size(detections) > self._max_size(self._best_dets)
#         return False

#     def _max_size(self, detections: list) -> int:
#         if not detections:
#             return -1
#         return max(self.SIZE_ORDER.get(d["size_label"], 0) for d in detections)

#     def _make_item(self) -> dict:
#         return {
#             "frame":      draw_detections(self._best_frame, self._best_dets),
#             "detections": self._best_dets,
#             "timestamp":  self._best_ts,
#         }

#     def _reset(self):
#         self._prev_count = 0
#         self._best_frame = None
#         self._best_dets  = []
#         self._best_ts    = None


# # ─────────────────────────────────────────────
# # Main Detection Loop
# # ─────────────────────────────────────────────
# def main():
#     parser = argparse.ArgumentParser(description="Puddle Detection System (YOLO26 OpenVINO)")
#     parser.add_argument("--model",      required=True,
#                         help="Path to OpenVINO model folder (contains .xml)")
#     parser.add_argument("--source",     required=True,
#                         help="RTSP URL or video file path")
#     parser.add_argument("--device",     default=Config.DEVICE,
#                         choices=["CPU", "GPU"],
#                         help="OpenVINO device: CPU (default) or GPU")
#     parser.add_argument("--frame-skip", type=int,   default=Config.FRAME_SKIP,
#                         help=f"Process every Nth frame (default: {Config.FRAME_SKIP})")
#     parser.add_argument("--input-size", type=int,   default=Config.INPUT_RESOLUTION,
#                         choices=[320, 416, 640, 800],
#                         help=f"Inference resolution (default: {Config.INPUT_RESOLUTION})")
#     parser.add_argument("--conf",       type=float, default=Config.CONFIDENCE_THRESHOLD,
#                         help=f"Confidence threshold (default: {Config.CONFIDENCE_THRESHOLD})")
#     parser.add_argument("--no-debug",   action="store_true",
#                         help="Force headless mode (DEBUG=False) — no OpenCV window")
#     args = parser.parse_args()

#     # Apply CLI overrides
#     Config.MODEL_PATH           = args.model
#     Config.DEVICE               = args.device
#     Config.FRAME_SKIP           = args.frame_skip
#     Config.INPUT_RESOLUTION     = args.input_size
#     Config.CONFIDENCE_THRESHOLD = args.conf

#     # --no-debug flag se headless force kar sakte hain
#     if args.no_debug:
#         Config.DEBUG = False

#     camera_ip = extract_camera_ip(args.source)

#     log.info("🚀 Starting Puddle Detection System")
#     log.info(f"   Source      : {args.source}")
#     log.info(f"   Camera IP   : {camera_ip}")
#     log.info(f"   Model       : {Config.MODEL_PATH}")
#     log.info(f"   Device      : {Config.DEVICE}")
#     log.info(f"   Frame Skip  : {Config.FRAME_SKIP}")
#     log.info(f"   Input Size  : {Config.INPUT_RESOLUTION}")
#     log.info(f"   Confidence  : {Config.CONFIDENCE_THRESHOLD}")
#     log.info(f"   DEBUG mode  : {Config.DEBUG}")
#     log.info(f"   Architecture: CameraThread + InferenceMain + DebugThread + FrameSaver")

#     # ── Thread 1: Camera (always running) ─────────────────────────────
#     camera_thread = CameraThread(args.source, Config)

#     # ── Inference Engine ───────────────────────────────────────────────
#     engine = InferenceEngine(Config)

#     # ── Thread 4: Frame Saver (background disk write) ─────────────────
#     save_queue: queue.Queue = queue.Queue(maxsize=Config.SAVE_QUEUE_MAXSIZE)
#     saver        = FrameSaver(Config, save_queue)
#     saver_thread = threading.Thread(target=saver.run, daemon=True, name="FrameSaver")
#     saver_thread.start()

#     # ── Thread 3: Debug display (only if DEBUG=True) ──────────────────
#     debug_thread = DebugThread(Config) if Config.DEBUG else None

#     # ── Saver state ───────────────────────────────────────────────────
#     count_saver = CountBasedSaver()
#     frame_count = 0

#     # ── Startup: wait for first frame ─────────────────────────────────
#     log.info("⏳ Waiting for first frame...")
#     wait_start = time.time()
#     while camera_thread.latest_frame() is None:
#         if time.time() - wait_start > 15:
#             log.error("❌ No frame received in 15s — check source.")
#             break
#         time.sleep(0.05)

#     log.info("✅ System ready. Press 'q' to quit (debug mode only).")

#     # ══════════════════════════════════════════════════════════════════
#     # MAIN INFERENCE LOOP
#     # Yeh loop sirf inference + save karta hai.
#     # Camera read  → CameraThread (alag thread)
#     # Display      → DebugThread  (alag thread)
#     # Disk write   → FrameSaver   (alag thread)
#     # ══════════════════════════════════════════════════════════════════
#     try:
#         while True:
#             # ── Check quit (debug thread se) ──────────────────────────
#             if debug_thread and debug_thread.quit_requested():
#                 log.info("🛑 Quit requested — shutting down.")
#                 break

#             # ── 1. Get latest frame (NON-BLOCKING) ────────────────────
#             frame = camera_thread.latest_frame()
#             if frame is None:
#                 # Camera thread abhi tak connect nahi hui — thoda wait
#                 time.sleep(0.01)
#                 continue

#             frame_count += 1

#             # ── 2. Frame Skip ──────────────────────────────────────────
#             # Skipped frames mein sirf event pump (no imshow redraw)
#             # Pehle: last_annotated imshow karta tha → same frame baar baar
#             #        = slow motion effect
#             # Ab:    sirf waitKey(1) via DebugThread queue — no redraw
#             if frame_count % Config.FRAME_SKIP != 0:
#                 continue   # DebugThread apna kaam karta rehta hai

#             # ── 3. Preprocess ──────────────────────────────────────────
#             resized = cv2.resize(
#                 frame,
#                 (Config.INPUT_RESOLUTION, Config.INPUT_RESOLUTION)
#             )

#             # ── 4. YOLO26 Inference (NMS-free) ─────────────────────────
#             detections = engine.infer(resized, original_frame=frame)

#             # ── 5. Count-Based Save ─────────────────────────────────────
#             save_items = count_saver.update(frame, detections)
#             for item in save_items:
#                 item["camera_ip"] = camera_ip
#                 try:
#                     save_queue.put_nowait(item)
#                     sizes = [d["size_label"] for d in item["detections"]]
#                     log.info(f"🎯 Queued | count: {len(item['detections'])} | sizes: {sizes}")
#                 except queue.Full:
#                     log.debug("Save queue full — skipping.")

#             # ── 6. Debug Display (non-blocking, alag thread) ───────────
#             if debug_thread:
#                 annotated = draw_detections(frame.copy(), detections)
#                 # prev_count ab public property se access hota hai
#                 debug_thread.show(annotated, len(detections), count_saver.prev_count)

#     except KeyboardInterrupt:
#         log.info("🛑 KeyboardInterrupt — shutting down.")

#     # ── Cleanup ────────────────────────────────────────────────────────
#     log.info("🧹 Cleaning up...")

#     # Bachi hui best frame save karo
#     for item in count_saver.flush():
#         item["camera_ip"] = camera_ip
#         try:
#             save_queue.put_nowait(item)
#         except queue.Full:
#             pass

#     # Threads stop karo
#     camera_thread.release()

#     if debug_thread:
#         debug_thread.stop()

#     # FrameSaver ko shutdown signal
#     save_queue.put(None)
#     saver_thread.join(timeout=5)

#     log.info("👋 Done.")


# if __name__ == "__main__":
#     main()























"""
╔══════════════════════════════════════════════════════╗
║         PUDDLE DETECTION SYSTEM - Intel CPU          ║
║         OpenVINO · YOLO26 NMS-Free · Fully Offline   ║
╚══════════════════════════════════════════════════════╝

Usage:
    python puddle_detector.py --model best_openvino_model --source rtsp://admin:pass@192.168.80.25:554
    python puddle_detector.py --model best_openvino_model --source video.mp4 --frame-skip 3 --conf 0.5
    python puddle_detector.py --model best_openvino_model --source video.mp4 --no-debug   # headless

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ARCHITECTURE (3 threads):

  Thread 1 — CameraThread   : sirf frame read karta hai (RTSP buffer flush)
  Thread 2 — Main/Inference : YOLO inference + save logic
  Thread 3 — DebugThread    : sirf imshow/waitKey (DEBUG=True pe)
  Thread 4 — FrameSaver     : disk pe save (background)

  Kyun alag threads?
  - Camera read + RTSP reconnect main loop block karta tha
  - imshow/waitKey GUI event loop block karta tha inference ko
  - Ab inference pure CPU le sakta hai bina interruption ke

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIXES IN THIS VERSION:
  1. CameraThread  — camera alag thread mein, main loop kabhi block nahi hogi
  2. DebugThread   — imshow/waitKey alag thread mein, inference block nahi hogi
  3. RTSP lag fix  — grab()+retrieve() in camera_source.py
  4. Frame skip fix — skipped frames mein sirf waitKey(1), no imshow redraw
  5. _prev_count   — private attribute direct access hata, public property use
  6. socket leak   — image_uploader.py mein fix (with block)
  7. conf <= thr   — strict threshold (< tha pehle)
  8. CPU pinning   — OpenVINO ENABLE_CPU_PINNING=YES for accuracy
"""

import argparse
import cv2
import threading
import queue
import logging
import re
import time
from datetime import datetime

import numpy as np

from config import Config
from inference_engine import InferenceEngine
from frame_saver import FrameSaver
from camera_source import CameraSource

# ─────────────────────────────────────────────
# Logging Setup
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if Config.DEBUG else logging.INFO,
    format="[%(asctime)s] %(levelname)s · %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("PuddleDetector")


# ─────────────────────────────────────────────
# Extract IP from RTSP URL or return "file"
# ─────────────────────────────────────────────
def extract_camera_ip(source: str) -> str:
    if source.lower().startswith("rtsp://"):
        match = re.search(r"@([\d.]+)", source)
        if match:
            return match.group(1)
        match = re.search(r"rtsp://([^:/]+)", source)
        if match:
            return match.group(1)
    return "file"


# ─────────────────────────────────────────────
# Resize frame for debug window
# ─────────────────────────────────────────────
def resize_for_display(frame: np.ndarray, target_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / w
    return cv2.resize(frame, (target_width, int(h * scale)), interpolation=cv2.INTER_LINEAR)


# ─────────────────────────────────────────────
# Letterbox resize — aspect ratio maintain karo
#
# Ultralytics training mein yahi hota hai by default.
# Isliye inference mein bhi yahi karna zaroori hai —
# warna training aur inference ka input mismatch hoga
# aur accuracy kharab hogi.
#
# Kaise kaam karta hai:
#   1. Max side (width ya height) ko target_size pe scale karo
#   2. Dono sides proportionally chhoti hongi — shape same rahega
#   3. Bacha hua space gray (114) se fill karo — upar/neeche ya left/right
#
# Returns:
#   canvas   — 640×640 letterboxed image (model ko yeh dena hai)
#   scale    — kitna scale hua (coordinates wapas laane ke liye)
#   pad_top  — upar kitne px gray padding lagi
#   pad_left — left mein kitne px gray padding lagi
#
# Example (1280×720 camera, target=640):
#   scale    = 640/1280 = 0.5
#   new_w    = 640, new_h = 360
#   pad_top  = (640-360)//2 = 140  (upar aur neeche 140px gray)
#   pad_left = 0                    (width already 640 hai)
# ─────────────────────────────────────────────
def letterbox_frame(frame: np.ndarray, target_size: int):
    h, w    = frame.shape[:2]
    scale   = target_size / max(h, w)
    new_w   = int(w * scale)
    new_h   = int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas  = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    pad_top  = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return canvas, scale, pad_top, pad_left


# ─────────────────────────────────────────────
# Draw bounding boxes + size labels
# ─────────────────────────────────────────────
SIZE_COLORS = {
    "small":  (0, 255, 0),
    "medium": (0, 165, 255),
    "large":  (0, 0, 255),
}

def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["size_label"]
        conf  = det["confidence"]
        color = SIZE_COLORS.get(label, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label.upper()} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


# ─────────────────────────────────────────────
# CameraThread — Dedicated camera read thread
#
# Kyun zaruri hai:
#   Pehle main loop mein camera.read() call hoti thi.
#   RTSP pe yeh kabhi kabhi block ho jaati thi (reconnect, network hiccup).
#   Jab camera block tha, inference bhi ruk jaati thi.
#
# Ab:
#   CameraThread continuously read karta rehta hai alag thread mein.
#   latest_frame() sirf last available frame return karta hai — non-blocking.
#   Main inference loop kabhi block nahi hogi camera ke liye.
#
# Queue size = CAMERA_QUEUE_SIZE (config mein):
#   - Sirf latest frame chahiye → queue size 1-2 kaafi hai
#   - Zyada rakha to stale frames aa sakte hain (lag wapas)
# ─────────────────────────────────────────────
class CameraThread:
    """
    Alag thread mein camera continuously read karta hai.
    Main loop sirf latest frame uthata hai — non-blocking.
    """

    def __init__(self, source: str, config):
        self._cam        = CameraSource(source, config)
        self._config     = config
        self._is_rtsp    = source.lower().startswith("rtsp://")
        self._lock       = threading.Lock()
        self._frame      = None       # latest valid frame
        self._running    = True
        self._thread     = threading.Thread(
            target=self._run,
            daemon=True,
            name="CameraThread"
        )
        self._thread.start()
        log.info("🎥 CameraThread started.")

    def _run(self):
        """
        Continuously read frames — store only latest.

        CPU SPIKE FIX:
        Video file pe cap.read() bohot fast return karta hai (disk se).
        Bina sleep ke yeh loop thousands of times/sec spin karta hai
        aur ek poora CPU core 100% pe waste hoti hai.

        Solution: source ke hisaab se appropriate sleep daalo.
          - Video file : 1ms sleep (1000 FPS cap — inference se kaafi fast)
          - RTSP       : koi sleep nahi — network latency natural pacing deta hai
                         (grab() khud block karta hai jab tak frame available na ho)
        """
        while self._running:
            ret, frame = self._cam.read()
            if ret and frame is not None:
                with self._lock:
                    self._frame = frame
                # Video file ke liye CPU throttle
                # RTSP pe yeh skip karo — grab() already blocks naturally
                if not self._is_rtsp:
                    time.sleep(0.001)   # 1ms = max 1000 FPS, CPU core free rehti hai
            else:
                log.warning("⚠️  CameraThread: read failed — reconnecting...")
                self._cam.reconnect()

    def latest_frame(self):
        """
        Latest available frame return karo.
        Non-blocking — agar abhi tak koi frame nahi aaya to None return.
        """
        with self._lock:
            return self._frame

    def release(self):
        self._running = False
        self._thread.join(timeout=3)
        self._cam.release()
        log.info("🎥 CameraThread stopped.")


# ─────────────────────────────────────────────
# DebugThread — Dedicated OpenCV display thread
#
# Kyun zaruri hai:
#   imshow() + waitKey() ek GUI event loop chalata hai.
#   Agar yeh main inference thread mein ho:
#     - waitKey(1) = minimum 1ms block (practically zyada)
#     - Har frame ke baad GUI process hoti hai
#     - Inference FPS drop hoti hai
#
# Ab:
#   DebugThread ek separate queue se annotated frames leta hai.
#   imshow sirf is thread mein run hoti hai.
#   Inference thread kabhi GUI ke liye wait nahi karti.
#
# NOTE: OpenCV ka imshow MAIN thread mein hona chahiye kuch systems pe.
#   Isliye DebugThread mein cv2.startWindowThread() call karo (Linux).
#   Windows pe yeh issue nahi hota.
#
# PRODUCTION (DEBUG=False):
#   DebugThread bilkul start nahi hoti — zero overhead.
# ─────────────────────────────────────────────
class DebugThread:
    """
    Alag thread mein OpenCV display chalao.
    Inference thread ko kabhi GUI ke liye block na hone do.

    Usage:
        debug = DebugThread(config)
        debug.show(annotated_frame, det_count, prev_count)
        # ...
        debug.stop()
    """

    def __init__(self, config):
        self._config  = config
        self._queue   = queue.Queue(maxsize=2)   # 2 se zyada mat rakho — lag avoid
        self._running = True
        self._quit    = False   # 'q' press detect
        self._thread  = threading.Thread(
            target=self._run,
            daemon=True,
            name="DebugThread"
        )
        self._thread.start()
        log.info("🖥️  DebugThread started.")

    def _run(self):
        """Display loop — sirf is thread mein imshow/waitKey."""
        # Linux pe OpenCV GUI thread initialize karo
        try:
            cv2.startWindowThread()
        except Exception:
            pass  # Windows pe yeh nahi hota — ignore

        while self._running:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                # Koi frame nahi — sirf event pump karo
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self._quit = True
                continue

            if item is None:
                break

            frame, det_count, prev_count = item

            # Debug overlay
            cv2.putText(
                frame,
                f"Det: {det_count}  Prev: {prev_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            display = resize_for_display(frame, self._config.DEBUG_WINDOW_WIDTH)
            cv2.imshow("Puddle Detector", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                self._quit = True

            self._queue.task_done()

        cv2.destroyAllWindows()
        log.info("🖥️  DebugThread stopped.")

    def show(self, frame: np.ndarray, det_count: int, prev_count: int):
        """
        Frame display ke liye queue mein daalo.
        Non-blocking — agar queue full hai to skip karo (display drop OK hai).
        """
        try:
            self._queue.put_nowait((frame, det_count, prev_count))
        except queue.Full:
            pass  # display drop — inference miss nahi hogi

    def quit_requested(self) -> bool:
        """User ne 'q' press kiya?"""
        return self._quit

    def stop(self):
        self._running = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=3)


# ─────────────────────────────────────────────
# Count-Based Peak Saver
#
# (Logic as-is — medium issues intentionally unchanged)
#
# Concept:
#   Har puddle ko ek ID milti hai (A, B, C...) — lowest ID = "anchor"
#   Jab tak anchor dikh raha hai, best frame track karo.
#   Jaise hi count ghata (= anchor/lowest ID wala chala gaya):
#     → Peak frame SAVE karo
#     → Naya anchor = jo abhi bhi dikh rahe hain (next lowest)
#     → Fresh best start karo current frame se
# ─────────────────────────────────────────────
class CountBasedSaver:

    SIZE_ORDER = {"small": 0, "medium": 1, "large": 2}

    def __init__(self):
        self._prev_count = 0
        self._best_frame = None
        self._best_dets  = []
        self._best_ts    = None

    # ── Public property — private attribute directly access nahi karna ──
    @property
    def prev_count(self) -> int:
        """Current prev_count value — debug display ke liye."""
        return self._prev_count

    def update(self, frame: np.ndarray, detections: list) -> list:
        """
        Har processed frame pe call karo.
        Returns list of save-items (usually 0 or 1).
        """
        curr_count = len(detections)
        save_items = []

        if curr_count > 0:
            if self._is_better(detections):
                self._best_frame = frame.copy()
                self._best_dets  = detections
                self._best_ts    = datetime.now()

            if curr_count < self._prev_count and self._best_frame is not None:
                save_items.append(self._make_item())
                self._best_frame = frame.copy()
                self._best_dets  = detections
                self._best_ts    = datetime.now()

        else:
            if self._prev_count > 0 and self._best_frame is not None:
                save_items.append(self._make_item())
                self._reset()

        self._prev_count = curr_count
        return save_items

    def flush(self) -> list:
        """Shutdown pe bachi hui frame save karo."""
        if self._best_frame is not None and self._best_dets:
            return [self._make_item()]
        return []

    # ── Helpers ───────────────────────────────
    def _is_better(self, detections: list) -> bool:
        if self._best_frame is None:
            return True
        curr = len(detections)
        best = len(self._best_dets)
        if curr > best:
            return True
        if curr == best:
            return self._max_size(detections) > self._max_size(self._best_dets)
        return False

    def _max_size(self, detections: list) -> int:
        if not detections:
            return -1
        return max(self.SIZE_ORDER.get(d["size_label"], 0) for d in detections)

    def _make_item(self) -> dict:
        return {
            "frame":      draw_detections(self._best_frame, self._best_dets),
            "detections": self._best_dets,
            "timestamp":  self._best_ts,
        }

    def _reset(self):
        self._prev_count = 0
        self._best_frame = None
        self._best_dets  = []
        self._best_ts    = None


# ─────────────────────────────────────────────
# Main Detection Loop
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Puddle Detection System (YOLO26 OpenVINO)")
    parser.add_argument("--model",      required=True,
                        help="Path to OpenVINO model folder (contains .xml)")
    parser.add_argument("--source",     required=True,
                        help="RTSP URL or video file path")
    parser.add_argument("--device",     default=Config.DEVICE,
                        choices=["CPU", "GPU"],
                        help="OpenVINO device: CPU (default) or GPU")
    parser.add_argument("--frame-skip", type=int,   default=Config.FRAME_SKIP,
                        help=f"Process every Nth frame (default: {Config.FRAME_SKIP})")
    parser.add_argument("--input-size", type=int,   default=Config.INPUT_RESOLUTION,
                        choices=[320, 416, 640, 736, 800],
                        help=f"Inference resolution (default: {Config.INPUT_RESOLUTION})")
    parser.add_argument("--conf",       type=float, default=Config.CONFIDENCE_THRESHOLD,
                        help=f"Confidence threshold (default: {Config.CONFIDENCE_THRESHOLD})")
    parser.add_argument("--no-debug",   action="store_true",
                        help="Force headless mode (DEBUG=False) — no OpenCV window")
    args = parser.parse_args()

    # Apply CLI overrides
    Config.MODEL_PATH           = args.model
    Config.DEVICE               = args.device
    Config.FRAME_SKIP           = args.frame_skip
    Config.INPUT_RESOLUTION     = args.input_size
    Config.CONFIDENCE_THRESHOLD = args.conf

    # --no-debug flag se headless force kar sakte hain
    if args.no_debug:
        Config.DEBUG = False

    camera_ip = extract_camera_ip(args.source)

    log.info("🚀 Starting Puddle Detection System")
    log.info(f"   Source      : {args.source}")
    log.info(f"   Camera IP   : {camera_ip}")
    log.info(f"   Model       : {Config.MODEL_PATH}")
    log.info(f"   Device      : {Config.DEVICE}")
    log.info(f"   Frame Skip  : {Config.FRAME_SKIP}")
    log.info(f"   Input Size  : {Config.INPUT_RESOLUTION}")
    log.info(f"   Confidence  : {Config.CONFIDENCE_THRESHOLD}")
    log.info(f"   DEBUG mode  : {Config.DEBUG}")
    log.info(f"   Architecture: CameraThread + InferenceMain + DebugThread + FrameSaver")

    # ── Thread 1: Camera (always running) ─────────────────────────────
    camera_thread = CameraThread(args.source, Config)

    # ── Inference Engine ───────────────────────────────────────────────
    engine = InferenceEngine(Config)

    # ── Thread 4: Frame Saver (background disk write) ─────────────────
    save_queue: queue.Queue = queue.Queue(maxsize=Config.SAVE_QUEUE_MAXSIZE)
    saver        = FrameSaver(Config, save_queue)
    saver_thread = threading.Thread(target=saver.run, daemon=True, name="FrameSaver")
    saver_thread.start()

    # ── Thread 3: Debug display (only if DEBUG=True) ──────────────────
    debug_thread = DebugThread(Config) if Config.DEBUG else None

    # ── Saver state ───────────────────────────────────────────────────
    count_saver = CountBasedSaver()
    frame_count = 0
    _fps_count   = 0
    _fps_last    = time.time()

    # ── Startup: wait for first frame ─────────────────────────────────
    log.info("⏳ Waiting for first frame...")
    wait_start = time.time()
    while camera_thread.latest_frame() is None:
        if time.time() - wait_start > 15:
            log.error("❌ No frame received in 15s — check source.")
            break
        time.sleep(0.05)

    log.info("✅ System ready. Press 'q' to quit (debug mode only).")

    # ══════════════════════════════════════════════════════════════════
    # MAIN INFERENCE LOOP
    # Yeh loop sirf inference + save karta hai.
    # Camera read  → CameraThread (alag thread)
    # Display      → DebugThread  (alag thread)
    # Disk write   → FrameSaver   (alag thread)
    # ══════════════════════════════════════════════════════════════════
    try:
        while True:
            # ── Check quit (debug thread se) ──────────────────────────
            if debug_thread and debug_thread.quit_requested():
                log.info("🛑 Quit requested — shutting down.")
                break

            # ── 1. Get latest frame (NON-BLOCKING) ────────────────────
            frame = camera_thread.latest_frame()
            if frame is None:
                # Camera thread abhi tak connect nahi hui — thoda wait
                time.sleep(0.01)
                continue

            frame_count += 1

            # ── 2. Frame Skip ──────────────────────────────────────────
            # Skipped frames mein sirf event pump (no imshow redraw)
            # time.sleep(0.001) — inference loop ko bhi CPU spin se bachao
            # FRAME_SKIP=2 pe: har doosri iteration mein 1ms sleep
            # = inference FPS pe koi effect nahi, CPU usage ~15-20% kam
            if frame_count % Config.FRAME_SKIP != 0:
                time.sleep(0.001)  # CPU spin prevent — 1ms kaafi hai
                continue   # DebugThread apna kaam karta rehta hai

            # ── 3. Preprocess — Letterbox ──────────────────────────────
            # Direct cv2.resize ki jagah letterbox use karo.
            # Aspect ratio maintain hota hai — model ko wahi input milta hai
            # jo training mein tha (Ultralytics default = letterbox).
            # scale, pad_top, pad_left inference_engine ko pass hote hain
            # taaki coordinates sahi original frame pe map ho sakein.
            resized, scale, pad_top, pad_left = letterbox_frame(
                frame, Config.INPUT_RESOLUTION
            )

            # ── 4. YOLO26 Inference (NMS-free) ─────────────────────────
            detections = engine.infer(
                resized, original_frame=frame,
                scale=scale, pad_top=pad_top, pad_left=pad_left
            )


            _fps_count += 1
            if _fps_count >= 30:
                _elapsed  = time.time() - _fps_last
                log.info(f"⚡ Inference FPS: {_fps_count / _elapsed:.1f}")
                _fps_count = 0
                _fps_last  = time.time()

            # ── 5. Count-Based Save ─────────────────────────────────────
            save_items = count_saver.update(frame, detections)
            for item in save_items:
                item["camera_ip"]  = camera_ip
                item["input_size"] = Config.INPUT_RESOLUTION   # filename mein lagega
                try:
                    save_queue.put_nowait(item)
                    sizes = [d["size_label"] for d in item["detections"]]
                    log.info(f"🎯 Queued | count: {len(item['detections'])} | sizes: {sizes}")
                except queue.Full:
                    log.debug("Save queue full — skipping.")

            # ── 6. Debug Display (non-blocking, alag thread) ───────────
            if debug_thread:
                annotated = draw_detections(frame.copy(), detections)
                # prev_count ab public property se access hota hai
                debug_thread.show(annotated, len(detections), count_saver.prev_count)

    except KeyboardInterrupt:
        log.info("🛑 KeyboardInterrupt — shutting down.")

    # ── Cleanup ────────────────────────────────────────────────────────
    log.info("🧹 Cleaning up...")

    # Bachi hui best frame save karo
    for item in count_saver.flush():
        item["camera_ip"]  = camera_ip
        item["input_size"] = Config.INPUT_RESOLUTION
        try:
            save_queue.put_nowait(item)
        except queue.Full:
            pass

    # Threads stop karo
    camera_thread.release()

    if debug_thread:
        debug_thread.stop()

    # FrameSaver ko shutdown signal
    save_queue.put(None)
    saver_thread.join(timeout=5)

    log.info("👋 Done.")


if __name__ == "__main__":
    main()