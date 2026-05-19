import cv2
import numpy as np
import time
import os
from openvino.runtime import Core

# ================= CONFIG =================
MODEL_XML = r"C:\Users\RST-User\Desktop\puddle\08_04_2026\newbest_openvino_model\best.xml"
RTSP_URL = "rtsp://admin:admin@192.168.1.2:554/rtsp/streaming?channel=01&subtype=1"

INPUT_SIZE = 640
CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.5

SAVE_DIR = "detections"
os.makedirs(SAVE_DIR, exist_ok=True)
# =========================================


# 🔹 Letterbox (NO distortion)
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    img = cv2.copyMakeBorder(resized, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)

    return img, r, (dw, dh)


# 🔹 Load OpenVINO model
core = Core()
model = core.read_model(MODEL_XML)
compiled_model = core.compile_model(model, "CPU")

input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)

print("✅ YOLO26 OpenVINO model loaded")


# 🔹 RTSP setup (smooth)
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("❌ RTSP not opened")
    exit()


# 🔹 Main Loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame drop")
        continue

    orig = frame.copy()
    h, w = frame.shape[:2]

    # ========= PREPROCESS =========
    img, ratio, (dw, dh) = letterbox(frame, (INPUT_SIZE, INPUT_SIZE))

    img = img[:, :, ::-1]  # BGR → RGB
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)

    # ========= INFERENCE =========
    outputs = compiled_model([img])[output_layer]
    preds = np.squeeze(outputs)

    boxes = []
    scores = []
    class_ids = []

    # 🔥 YOLO26 decoding
    for pred in preds:
        x, y, w_box, h_box = pred[:4]

        class_scores = pred[4:]
        class_id = np.argmax(class_scores)
        conf = class_scores[class_id]

        if conf < CONF_THRESHOLD:
            continue

        # xywh → xyxy
        x1 = x - w_box / 2
        y1 = y - h_box / 2
        x2 = x + w_box / 2
        y2 = y + h_box / 2

        # reverse letterbox
        x1 = (x1 - dw) / ratio
        y1 = (y1 - dh) / ratio
        x2 = (x2 - dw) / ratio
        y2 = (y2 - dh) / ratio

        x1 = int(max(0, x1))
        y1 = int(max(0, y1))
        x2 = int(min(w, x2))
        y2 = int(min(h, y2))

        boxes.append([x1, y1, x2, y2])
        scores.append(float(conf))
        class_ids.append(class_id)

    # ========= NMS =========
    indices = cv2.dnn.NMSBoxes(
        [ [b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in boxes ],
        scores,
        CONF_THRESHOLD,
        IOU_THRESHOLD
    )

    detected = False

    # ========= DRAW =========
    if len(indices) > 0:
        for i in indices.flatten():
            x1, y1, x2, y2 = boxes[i]
            conf = scores[i]

            detected = True

            cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(orig, f"Pothole {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

    # ========= SAVE IMAGE (NO LIMIT) =========
    if detected:
        filename = os.path.join(
            SAVE_DIR,
            f"pothole_{int(time.time()*1000)}.jpg"
        )
        cv2.imwrite(filename, orig)
        print(f"📸 Saved: {filename}")

    # ========= DISPLAY =========
    cv2.imshow("YOLO26 Pothole Detection (OpenVINO)", orig)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()