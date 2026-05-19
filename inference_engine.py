"""
inference_engine.py — YOLO26-Optimized Inference Engine (OpenVINO)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YOLO26 OpenVINO output shape: [1, 300, 6]
  → 300 predictions (NMS-free, already filtered by model)
  → 6 values per prediction: [x1, y1, x2, y2, confidence, class_id]
  → Coordinates are in INPUT_RESOLUTION space (e.g. 0–640)

ACCURACY NOTES:
  - OpenVINO LATENCY hint use karo (already set below)
  - CPU inference ke liye NUM_STREAMS=1 best hai (no batching overhead)
  - Input size 640 → highest accuracy
  - conf <= threshold: exactly threshold wale bhi skip honge (strict)

LETTERBOX FIX:
  - infer() ab scale, pad_top, pad_left accept karta hai
  - _parse_output() padding hatata hai coordinates se
  - _size() area ko model space mein convert karke ratio calculate karta hai
    taaki size label sahi rahe (same % thresholds, sahi area)
  - Filename mein area original frame ka hi jaata hai (real world pixels)
"""

import logging
import os
import numpy as np
import cv2

log = logging.getLogger("InferenceEngine")


class InferenceEngine:
    def __init__(self, config):
        self.config    = config
        self.conf_thr  = config.CONFIDENCE_THRESHOLD
        self.input_res = config.INPUT_RESOLUTION
        self._load_model()

    # ─────────────────────────────────────────────────
    # Model Loading — OpenVINO only
    # ─────────────────────────────────────────────────
    def _load_model(self):
        path = str(self.config.MODEL_PATH)

        if not os.path.isdir(path):
            raise RuntimeError(f"MODEL_PATH must be an OpenVINO folder (got: '{path}')")

        xml_files = [f for f in os.listdir(path) if f.endswith(".xml")]
        if not xml_files:
            raise RuntimeError(f"No .xml file found in: '{path}'")

        try:
            try:
                from openvino import Core, Tensor as OVTensor
                import openvino as ov
            except ImportError:
                from openvino.runtime import Core, Tensor as OVTensor
                import openvino.runtime as ov

            xml = os.path.join(path, xml_files[0])
            log.info(f"[OV] Loading: {xml}")

            ie = Core()

            # ── CPU Accuracy + Performance Config ─────────────────
            # LATENCY hint: single request ke liye optimized (no batching)
            # Yeh CPU pe best accuracy + speed balance deta hai
            ie.set_property("CPU", {
                "PERFORMANCE_HINT":      "LATENCY",
                "INFERENCE_NUM_THREADS": "0",   # 0 = auto (all cores)
                "ENABLE_CPU_PINNING":    "YES",  # threads specific cores pe pin karo
            })

            model = ie.read_model(xml)

            # Fix dynamic shape → static [1, 3, H, W]
            res = self.input_res
            model.reshape([1, 3, res, res])
            log.info(f"[OV] Input reshaped to: [1, 3, {res}, {res}]")

            compiled = ie.compile_model(model, self.config.DEVICE.upper())

            self._ov_compiled = compiled
            self._ov_infer    = compiled.create_infer_request()
            self._ov          = ov

            log.info(f"✅ OpenVINO ready | device: {self.config.DEVICE.upper()}")

        except ImportError:
            raise RuntimeError("OpenVINO not installed. Run: pip install openvino")
        except Exception as e:
            raise RuntimeError(f"OpenVINO load error: {e}")

    # ─────────────────────────────────────────────────
    # Public Inference Entry Point
    #
    # LETTERBOX FIX:
    #   scale, pad_top, pad_left — puddle_detector.py ke
    #   letterbox_frame() se aate hain.
    #   Default values (1.0, 0, 0) pehle wala direct-resize
    #   behaviour maintain karte hain agar koi letterbox na kare.
    # ─────────────────────────────────────────────────
    def infer(self, resized_frame: np.ndarray, original_frame: np.ndarray,
              scale: float = 1.0, pad_top: int = 0, pad_left: int = 0) -> list:
        return self._infer_openvino(resized_frame, original_frame, scale, pad_top, pad_left)

    # ─────────────────────────────────────────────────
    # OpenVINO Inference
    # ─────────────────────────────────────────────────
    def _infer_openvino(self, resized, original, scale=1.0, pad_top=0, pad_left=0):
        blob = self._to_blob(resized)

        ov_tensor = self._ov.Tensor(blob)
        self._ov_infer.set_input_tensor(ov_tensor)
        self._ov_infer.infer()

        output = self._ov_infer.get_output_tensor(0).data.copy()
        log.debug(f"[OV] raw output shape: {output.shape}")

        return self._parse_output(output, original, scale, pad_top, pad_left)

    # ─────────────────────────────────────────────────
    # Output Parser — YOLO26 NMS-free: [1, 300, 6]
    # Each row: [x1, y1, x2, y2, confidence, class_id]
    # Coordinates: in input_res pixel space (letterbox space)
    #
    # LETTERBOX FIX:
    #   Model coordinates letterbox space mein hain (640×640).
    #   Original frame pe wapas laane ke liye:
    #     1. Padding hatao  : x1 - pad_left, y1 - pad_top
    #     2. Scale wapas    : / scale
    #   Area original frame mein calculate hota hai (filename ke liye).
    #   Size label ke liye area model space mein convert hota hai
    #   taaki same % thresholds kaam karein.
    # ─────────────────────────────────────────────────
    def _parse_output(self, output: np.ndarray, original: np.ndarray,
                      scale: float = 1.0, pad_top: int = 0, pad_left: int = 0) -> list:
        oh, ow = original.shape[:2]
        out    = np.squeeze(output)   # [1, 300, 6] → [300, 6]

        detections = []
        for row in out:
            x1_r, y1_r, x2_r, y2_r, conf, cls_id = row

            # STRICT threshold: conf <= thr wale skip karo
            # conf < thr  → boundary value (exactly 0.45) pass ho jaata tha
            # conf <= thr → strictly above threshold wale hi accept honge
            # Float32 mein exactly 0.45 aana rare hai, but intent clear hona chahiye
            if conf <= self.conf_thr:
                continue

            # LETTERBOX FIX:
            # Model ne coordinates letterbox (640×640) space mein diye hain.
            # Step 1: padding hatao (letterbox ke gray border ka offset)
            # Step 2: scale se divide karo → original frame coordinates milte hain
            x1 = int((x1_r - pad_left) / scale)
            y1 = int((y1_r - pad_top)  / scale)
            x2 = int((x2_r - pad_left) / scale)
            y2 = int((y2_r - pad_top)  / scale)

            # Clamp to frame bounds
            x1 = max(0, min(ow, x1))
            y1 = max(0, min(oh, y1))
            x2 = max(0, min(ow, x2))
            y2 = max(0, min(oh, y2))

            # Area original frame mein (real world pixels — filename ke liye)
            area = (x2 - x1) * (y2 - y1)
            if area <= 0:
                continue

            detections.append({
                "box":        (x1, y1, x2, y2),
                "confidence": float(conf),
                "area":       area,                        # original frame px² — filename mein jaata hai
                "size_label": self._size(area, scale),    # scale pass — model space mein compare hoga
            })

        log.debug(f"Detections (conf>{self.conf_thr}): {len(detections)}")
        return detections

    # ─────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────
    def _to_blob(self, frame: np.ndarray) -> np.ndarray:
        """BGR → RGB → float32 [0,1] → NCHW"""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(
            np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)
        )

    def _size(self, area: int, scale: float = 1.0) -> str:
        """
        Size classification — letterbox scale ke saath sahi kaam karta hai.

        LETTERBOX FIX:
          area abhi original frame mein hai (e.g. 1280×720 space).
          Lekin SIZE_SMALL_RATIO aur SIZE_MEDIUM_RATIO calibrate hain
          model ke INPUT_RESOLUTION² (640×640) ke basis pe.

          Isliye area ko model space mein convert karo pehle:
            area_in_model = area * scale²
            (scale = 640/1280 = 0.5 for 1280×720 → 640×360 letterbox)
            (scale² = 0.25 → area 4x chhota ho jaata hai model space mein)

          Phir ratio = area_in_model / (input_res²)
          Yeh same % thresholds se compare hoga — sahi result milega.

          Filename mein original area jaata hai (real world pixels) —
          _size() sirf label decide karta hai, area change nahi karta.

        Example (1280×720 camera, 640 model):
          scale = 640/1280 = 0.5
          Original puddle area = 20,000 px² (1280×720 space mein)
          Model space area = 20,000 × 0.25 = 5,000 px²
          total_pixels = 640² = 409,600
          ratio = 5,000 / 409,600 = 0.012 → "small" (< 0.037)

        Pehle (bina fix ke):
          ratio = 20,000 / 409,600 = 0.048 → "medium" (GALAT!)
        """
        area_in_model = area * (scale * scale)
        total_pixels  = self.input_res * self.input_res
        ratio = area_in_model / total_pixels
        if ratio <= self.config.SIZE_SMALL_RATIO:
            return "small"
        elif ratio <= self.config.SIZE_MEDIUM_RATIO:
            return "medium"
        return "large"
