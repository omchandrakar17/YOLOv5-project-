YOLOv5 Self-Driving Car Perception System
==========================================

SETUP STEPS:
------------
Step 1: Clone YOLOv5
  git clone https://github.com/ultralytics/yolov5.git
  cd yolov5
  pip install -r requirements.txt

Step 2: Copy all .py and .yaml files from this folder into the yolov5/ folder.

RUNNING THE SCRIPTS:
--------------------
1. Static Image Detection:
   python detect_image.py

2. Real-Time Webcam Detection:
   python detect_webcam.py

3. Video File Detection:
   python detect_video.py path/to/your/video.mp4

4. Custom Model Training:
   python train.py --img 640 --batch 16 --epochs 50 --data custom_dataset.yaml --weights yolov5s.pt --name my_model

5. Validate Trained Model:
   python val.py --data custom_dataset.yaml --weights runs/train/my_model/weights/best.pt

6. Detect with Custom Weights:
   python detect.py --weights runs/train/my_model/weights/best.pt --source path/to/images/

CUSTOM DATASET FOLDER STRUCTURE:
---------------------------------
custom_dataset/
  images/
    train/   <- put training images here
    val/     <- put validation images here
  labels/
    train/   <- YOLO format .txt label files
    val/

LABEL FORMAT (one line per object):
  class_id x_center y_center width height
  (all values between 0.0 and 1.0)
