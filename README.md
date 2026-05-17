# Student Attention & Activity Tracker

A real-time Computer Vision application that uses your webcam to monitor a student's attention and activities. It is capable of detecting if the student is looking away from the screen, using a cell phone, or eating/drinking.

## Features
- **Attention Tracking**: Uses Google's MediaPipe `FaceLandmarker` API to extract 3D facial landmarks and compute head pose rotation (Pitch, Yaw, Roll).
- **Phone Usage Detection**: Uses Ultralytics YOLOv8-nano to detect if a cell phone is in the frame.
- **Eating/Drinking Detection**: Uses YOLOv8 to detect cups, bottles, and food items like apples or sandwiches.
- **Performance Optimized**: Includes frame skipping for YOLO inference and status debouncing/smoothing to provide a fast, flicker-free experience on standard CPU hardware.

## Installation

1. Clone this repository.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
3. Activate the virtual environment:
   - Windows: `.\venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
4. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script to start the webcam feed:
```bash
python main.py
```

- Press `q` to gracefully exit the application.
- The very first time you run the script, it will automatically download the `yolov8n.pt` and `face_landmarker.task` AI model files.

## Tech Stack
- **Python 3**
- **OpenCV**: Webcam capture and UI rendering.
- **MediaPipe**: 3D Face Landmarking.
- **YOLOv8**: Real-time Object Detection.
