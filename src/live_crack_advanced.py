
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
import tensorflow as tf
import threading
import time

URL = "rtsp://100.30.0.84:554/stream"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "road_crack_unet_model.keras")

PATCH = 256
STRIDE = 192
threshold = 0.3
mode = "Patch-Based"

model = tf.keras.models.load_model(
    MODEL_PATH, compile=False
)

print("GPU:", tf.config.list_physical_devices("GPU"))

# GPU inference
@tf.function
def infer(image):
    return model(image, training=False)

# Warm-up
infer(tf.zeros((1, 256, 256, 3))).numpy()

# Camera connection
cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)

if not cap.isOpened():
    raise RuntimeError("Cannot connect to iPhone")

latest_frame = None
frame_id = 0
running = True
lock = threading.Lock()

# Keep only the latest decoded frame
def capture_frames():
    global latest_frame, frame_id, running

    while running:
        ret, frame = cap.read()

        if not ret:
            running = False
            break

        with lock:
            latest_frame = frame
            frame_id += 1

camera_thread = threading.Thread(
    target=capture_frames, daemon=True
)
camera_thread.start()

def predict(image):
    image = image.astype(np.float32) / 255.0
    batch = np.expand_dims(image, axis=0)
    return infer(batch).numpy()[0, :, :, 0]

# Method 1: whole-frame resizing
def baseline(frame):
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (256, 256))

    prediction = predict(resized)

    return cv2.resize(prediction, (w, h))

# Method 2: overlapping patches
def patch_based(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    ph = max(h, PATCH)
    pw = max(w, PATCH)

    rgb = cv2.copyMakeBorder(
        rgb, 0, ph-h, 0, pw-w,
        cv2.BORDER_REPLICATE
    )

    probability = np.zeros((ph, pw), np.float32)
    count = np.zeros((ph, pw), np.float32)

    ys = list(range(0, ph-PATCH+1, STRIDE))
    xs = list(range(0, pw-PATCH+1, STRIDE))

    if ys[-1] != ph-PATCH:
        ys.append(ph-PATCH)

    if xs[-1] != pw-PATCH:
        xs.append(pw-PATCH)

    for y in ys:
        for x in xs:
            patch = rgb[y:y+PATCH, x:x+PATCH]

            pred = predict(patch)

            probability[y:y+PATCH, x:x+PATCH] += pred
            count[y:y+PATCH, x:x+PATCH] += 1

    probability /= np.maximum(count, 1)

    return probability[:h, :w]

print("1 = Baseline")
print("2 = Patch-Based")
print("+ / - = Threshold")
print("Q = Exit")

last_id = -1

try:
    while running:

        with lock:
            if latest_frame is None or frame_id == last_id:
                frame = None
            else:
                frame = latest_frame.copy()
                last_id = frame_id

        if frame is None:
            time.sleep(0.005)
            continue

        start = time.perf_counter()

        if mode == "Baseline":
            prediction = baseline(frame)
        else:
            prediction = patch_based(frame)

        mask = prediction > threshold

        overlay = frame.copy()
        overlay[mask] = (0, 0, 255)

        result = cv2.addWeighted(
            frame, 0.4, overlay, 0.6, 0
        )

        elapsed = time.perf_counter() - start

        lines = [
            f"Mode: {mode}",
            f"Processing FPS: {1/elapsed:.1f}",
            f"Processing: {elapsed*1000:.1f} ms",
            f"Threshold: {threshold:.2f}",
            "1: Baseline | 2: Patch | +/- | Q"
        ]

        for i, line in enumerate(lines):
            cv2.putText(
                result, line,
                (15, 30 + i*30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )

        cv2.imshow("Advanced Road Crack Detection", result)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("1"):
            mode = "Baseline"
        elif key == ord("2"):
            mode = "Patch-Based"
        elif key in (ord("+"), ord("=")):
            threshold = min(0.95, threshold + 0.05)
        elif key == ord("-"):
            threshold = max(0.05, threshold - 0.05)

finally:
    running = False
    camera_thread.join(timeout=2)

    if not camera_thread.is_alive():
        cap.release()

    cv2.destroyAllWindows()
