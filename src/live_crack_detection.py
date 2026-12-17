
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
import tensorflow as tf
import time

URL = "rtsp://192.168.68.56:554/stream"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "road_crack_unet_model.keras")
THRESHOLD = 0.3

# Load trained U-Net
model = tf.keras.models.load_model(
    MODEL_PATH, compile=False
)

print("Model loaded successfully")
print("GPU:", tf.config.list_physical_devices("GPU"))

# Connect to iPhone
cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("Cannot connect to iPhone")
    exit(1)

print("Live crack detection started")

while True:
    start = time.perf_counter()

    ret, frame = cap.read()

    if not ret:
        print("Connection lost")
        break

    height, width = frame.shape[:2]

    # Preprocessing
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (256, 256))
    image = image.astype(np.float32) / 255.0
    image = np.expand_dims(image, axis=0)

    # U-Net prediction
    prediction = model(image, training=False).numpy()[0, :, :, 0]

    # Restore original resolution
    prediction = cv2.resize(prediction, (width, height))
    mask = prediction > THRESHOLD

    # Highlight detected cracks in red
    overlay = frame.copy()
    overlay[mask] = (0, 0, 255)

    result = cv2.addWeighted(
        frame, 0.5, overlay, 0.5, 0
    )

    elapsed = time.perf_counter() - start
    fps = 1 / elapsed

    # Display performance
    cv2.putText(
        result, "ROAD CRACK DETECTION",
        (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.putText(
        result, f"FPS: {fps:.1f}",
        (15, 65), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.putText(
        result, f"Latency: {elapsed * 1000:.1f} ms",
        (15, 95), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.putText(
        result, "Mode: Baseline U-Net",
        (15, 125), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.imshow("Live Road Crack Detection", result)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
