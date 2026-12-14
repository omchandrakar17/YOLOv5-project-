import torch
import cv2

model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)

model.conf = 0.25

image_path = "data/images/bus.jpg"
results = model(image_path)

results.print()

results.save(save_dir="runs/detect/image_result")

print("Detection complete. Output saved in runs/detect/image_result/")
