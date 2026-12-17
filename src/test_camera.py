
import os

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2

URL = "rtsp://192.168.68.56:554/stream"

cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("ERROR: Cannot connect to iPhone")
    exit(1)

print("iPhone camera connected successfully!")

while True:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Cannot receive frame")
        break

    cv2.imshow("iPhone Live Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
