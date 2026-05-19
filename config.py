"""
config.py — Puddle Detection System settings
Sab CLI args se override hote hain — yahan sirf fixed project settings hain.
"""


class Config:
    # ════════════════════════════════════════
    # 🐛 DEBUG MODE
    # True  → OpenCV window dikhao (development/testing only)
    # False → headless, no window (production — CPU waste nahi)
    #
    # NOTE: DEBUG=True sirf testing ke liye use karo.
    # Production mein False rakho — imshow + waitKey ek poora
    # thread block karta hai aur unnecessary CPU leta hai.
    # ════════════════════════════════════════
    DEBUG = True
    DEBUG_WINDOW_WIDTH = 640

    # ════════════════════════════════════════
    # ⚙️ DEVICE — CLI se override hoga (--device)
    # "CPU" → Intel CPU via OpenVINO (default)
    # "GPU" → Intel iGPU via OpenVINO
    # ════════════════════════════════════════
    DEVICE = "CPU"

    # ════════════════════════════════════════
    # 🧠 MODEL PATH — CLI se aata hai (--model)
    # ════════════════════════════════════════
    MODEL_PATH = ""

    # ════════════════════════════════════════
    # ⚙️ PERFORMANCE — CLI se override hoga
    # --frame-skip  default: 2
    # --input-size  default: 640
    #
    # ACCURACY NOTE:
    # FRAME_SKIP = 1  → har frame process ho (max accuracy, max CPU)
    # FRAME_SKIP = 2  → har doosra frame (balanced)
    # FRAME_SKIP = 3+ → fast lekin detections miss ho sakti hain
    #
    # INPUT_RESOLUTION = 640 → highest accuracy (recommended)
    # INPUT_RESOLUTION = 416 → faster lekin accuracy thodi kam
    # ════════════════════════════════════════
    FRAME_SKIP       = 1
    INPUT_RESOLUTION = 640

    # ════════════════════════════════════════
    # 🎯 DETECTION — CLI se override hoga
    # --conf  default: 0.45
    #
    # ACCURACY NOTE:
    # Confidence kam karo (0.3-0.4) → zyada detections, kuch false positives
    # Confidence badhaao (0.5-0.6)  → sirf strong detections, kuch miss
    # 0.45 balanced default hai
    # ════════════════════════════════════════
    CONFIDENCE_THRESHOLD = 0.45

    # ════════════════════════════════════════
    # 📏 PUDDLE SIZE CLASSIFICATION — DYNAMIC (input resolution ke basis pe)
    #
    # Static pixel values mat use karo — input size 640, 800, 1024 pe
    # same pixel threshold galat classification dega.
    #
    # Solution: ratio use karo (image total area ka %)
    #   total_pixels = INPUT_RESOLUTION²  (e.g. 640² = 409,600)
    #
    # SIZE_SMALL_RATIO  = 0.037  → top 3.7% area = "small"  threshold
    # SIZE_MEDIUM_RATIO = 0.122  → top 12.2% area = "medium" threshold
    #
    # Calibration (640×640 = 409,600 px²):
    #   small  max = 0.037 × 409,600 ≈ 15,155  px²  (≈ old 15,000)
    #   medium max = 0.122 × 409,600 ≈ 49,971  px²  (≈ old 50,000)
    #
    # At 1024×1024 = 1,048,576 px²:
    #   small  max = 0.037 × 1,048,576 ≈ 38,797 px²  (auto-scaled!)
    #   medium max = 0.122 × 1,048,576 ≈ 127,926 px² (auto-scaled!)
    #
    # Ratio adjust karna ho to yahan change karo — resolution se independent rahega.
    # ════════════════════════════════════════
    SIZE_SMALL_RATIO  = 0.037   # box_area / (res²) ≤ this → "small"
    SIZE_MEDIUM_RATIO = 0.122   # box_area / (res²) ≤ this → "medium", else → "large"

    # ════════════════════════════════════════
    # 💾 SAVING CONFIG
    # ════════════════════════════════════════
    OUTPUT_BASE_DIR    = "outputs"
    SAVE_QUEUE_MAXSIZE = 30

    # ════════════════════════════════════════
    # 🔄 RTSP RECONNECT
    # ════════════════════════════════════════
    RTSP_RECONNECT_DELAY = 3

    # ════════════════════════════════════════
    # 🎥 CAMERA THREAD
    # CameraThread ka internal queue size.
    # Zyada = zyada RAM, kam lag
    # Kam   = kam RAM, possible frame drop on burst
    # ════════════════════════════════════════
    CAMERA_QUEUE_SIZE = 2


















# # Basic - video file pe
# python puddle_detector.py --model best_openvino_model --source video.mp4

# # RTSP camera pe
# python puddle_detector.py --model best_openvino_model --source rtsp://admin:password@192.168.1.1:554

# # Intel iGPU use karo
# python puddle_detector.py --model best_openvino_model --source video.mp4 --device GPU

# # Production mode (no window, headless)
# python puddle_detector.py --model best_openvino_model --source video.mp4 --no-debug

# # Max accuracy mode
# python puddle_detector.py --model best_openvino_model --source video.mp4 --frame-skip 1 --conf 0.35

# # Custom confidence + input size
# python puddle_detector.py --model best_openvino_model --source video.mp4 --conf 0.45 --input-size 640



# 736 800 960 1024 960 1280 1600 1920 2048 2560 3840



# python "C:\Users\RST-User\Desktop\puddle\27_03_2026\puddle_detector.py" --model "C:\Users\RST-User\Desktop\puddle\27_03_2026\newbest_openvino_model" --source "rtsp://admin:admin@192.168.1.2:554/rtsp/streaming?channel=01&subtype=1" --conf 0.40 --input-size 736