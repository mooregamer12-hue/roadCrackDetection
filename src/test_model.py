import os

import tensorflow as tf
import numpy as np
import time

model = tf.keras.models.load_model(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "road_crack_unet_model.keras"),
    compile=False
)

image = np.random.rand(1, 256, 256, 3).astype(np.float32)

# Warm-up
for _ in range(5):
    model(image, training=False).numpy()

# Performance test
times = []

for _ in range(30):
    start = time.perf_counter()
    prediction = model(image, training=False).numpy()
    times.append(time.perf_counter() - start)

average = np.mean(times)

print("\n--- TEST RESULTS ---")
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
print("Output shape:", prediction.shape)
print(f"Average latency: {average * 1000:.2f} ms")
print(f"Inference FPS: {1 / average:.2f}")
print("TEST PASSED")
