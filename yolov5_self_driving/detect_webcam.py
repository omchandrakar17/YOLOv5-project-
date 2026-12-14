import torch
import cv2

model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)

model.conf = 0.25

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("YOLOv5 Real-Time Detection Running... Press 'q' to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Failed to read frame.")
        break

    results = model(frame)

    annotated_frame = results.render()[0]

    cv2.imshow("YOLOv5 Self-Driving Perception", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Detection stopped.")
