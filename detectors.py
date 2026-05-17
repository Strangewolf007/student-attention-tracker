import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO
import math
import os
import urllib.request

class AttentionDetector:
    def __init__(self):
        model_path = 'face_landmarker.task'
        if not os.path.exists(model_path):
            print("Downloading face_landmarker.task (MediaPipe model)...")
            urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", model_path)

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
            num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def extract_euler_angles(self, matrix):
        # Rotation matrix is the top-left 3x3
        R = matrix[:3, :3]
        sy = math.sqrt(R[0,0] * R[0,0] +  R[1,0] * R[1,0])
        singular = sy < 1e-6

        if not singular:
            x = math.atan2(R[2,1] , R[2,2])
            y = math.atan2(-R[2,0], sy)
            z = math.atan2(R[1,0], R[0,0])
        else:
            x = math.atan2(-R[1,2], R[1,1])
            y = math.atan2(-R[2,0], sy)
            z = 0

        return np.degrees([x, y, z])

    def get_head_pose(self, image):
        """Returns the head pose direction (Forward, Left, Right, Up, Down) and the processed image."""
        img_h, img_w, img_c = image.shape
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        detection_result = self.detector.detect(mp_image)
        
        direction = "Forward"
        
        if detection_result.facial_transformation_matrixes:
            matrix = detection_result.facial_transformation_matrixes[0]
            angles = self.extract_euler_angles(matrix)
            
            pitch = angles[0]
            yaw = angles[1]
            
            # Widened thresholds to make it less sensitive to slight movements
            if yaw < -25:
                direction = "Looking Left"
            elif yaw > 25:
                direction = "Looking Right"
            elif pitch < -15:
                direction = "Looking up"
            elif pitch > 20:
                direction = "Looking down"
            else:
                direction = "Forward"
                
            # Draw a simple dot on the nose to indicate detection
            if detection_result.face_landmarks:
                nose = detection_result.face_landmarks[0][1] # Nose tip
                x = int(nose.x * img_w)
                y = int(nose.y * img_h)
                cv2.circle(image, (x, y), 5, (255, 0, 0), -1)

        return direction, image

class ActivityDetector:
    def __init__(self):
        # Load YOLOv8n (nano version for speed)
        self.model = YOLO('yolov8n.pt') 
        
        # COCO class IDs: 67 is cell phone, 39 is bottle, 41 is cup, 46 is banana, 47 is apple, 48 is sandwich, 49 is orange, 50 is broccoli, 51 is carrot, 52 is hot dog, 53 is pizza, 54 is donut, 55 is cake.
        self.phone_class_id = 67
        self.food_class_ids = [39, 41, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]
        
        # Caching variables for performance optimization
        self.frame_counter = 0
        self.cached_boxes = []
        self.using_phone = False
        self.eating = False

    def detect_activity(self, image):
        """Returns detected activities (phone, eating) and the processed image with boxes."""
        self.frame_counter += 1
        
        # Performance Optimization: Only run YOLO every 4 frames (drastically reduces CPU usage/lag)
        if self.frame_counter % 4 == 1 or self.frame_counter == 1:
            results = self.model(image, verbose=False)
            
            self.using_phone = False
            self.eating = False
            self.cached_boxes = []
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    if conf > 0.4: # Confidence threshold
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        if cls_id == self.phone_class_id:
                            self.using_phone = True
                            self.cached_boxes.append((x1, y1, x2, y2, "Phone Detected", (0, 0, 255)))
                        elif cls_id in self.food_class_ids:
                            self.eating = True
                            self.cached_boxes.append((x1, y1, x2, y2, "Food/Drink Detected", (0, 255, 255)))

        # Always draw the cached bounding boxes, even on skipped frames
        for (x1, y1, x2, y2, label, color) in self.cached_boxes:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
        return self.using_phone, self.eating, image
