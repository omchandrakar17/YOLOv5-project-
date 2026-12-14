import torch
import cv2
import sys

model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)

model.conf = 0.25

if len(sys.argv) < 2:
    print("Usage: python detect_video.py path/to/video.mp4")
    exit()

video_path = sys.argv[1]

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video file: {video_path}")
    exit()

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))

out = cv2.VideoWriter("runs/detect/output_video.mp4",
                      cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

print(f"Processing video: {video_path}  (Press 'q' to quit early)")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

    annotated_frame = results.render()[0]

    out.write(annotated_frame)

    cv2.imshow("YOLOv5 Video Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Video detection complete. Output saved to runs/detect/output_video.mp4")
