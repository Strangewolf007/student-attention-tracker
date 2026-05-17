import cv2
import time
from detectors import AttentionDetector, ActivityDetector
from utils import draw_text_with_background
from collections import deque

def main():
    print("Initializing detectors...")
    attention_detector = AttentionDetector()
    activity_detector = ActivityDetector()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Lower resolution to drastically improve detection speed and reduce lag
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam feed...")
    
    # Smoothing queue to prevent the status from flickering too quickly
    status_history = deque(maxlen=15) # Keep track of the last 15 frames

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
            
        # Flip image horizontally for a later selfie-view display
        image = cv2.flip(image, 1)
        
        # 1. Detect Attention (Head Pose)
        head_direction, image = attention_detector.get_head_pose(image)
        
        # 2. Detect Activity (Phone/Eating)
        using_phone, eating, image = activity_detector.detect_activity(image)
        
        # Determine current frame warnings
        current_warnings = set()
        if head_direction != "Forward":
            current_warnings.add(f"Not Attentive ({head_direction})")
        if using_phone:
            current_warnings.add("Using Phone")
        if eating:
            current_warnings.add("Eating/Drinking")
            
        status_history.append(frozenset(current_warnings))
        
        # Smoothing Logic: only flag a warning if it appears in at least 7 out of the last 15 frames
        final_warnings = set()
        all_possible_warnings = set().union(*status_history)
        for warning in all_possible_warnings:
            count = sum(1 for hw in status_history if warning in hw)
            if count >= 7:
                final_warnings.add(warning)

        status_text = "Status: "
        status_color = (0, 255, 0) # Green by default
            
        if final_warnings:
            status_text += " | ".join(final_warnings)
            status_color = (0, 0, 255) # Red for warning
        else:
            status_text += "Attentive & Focused"
            
        # Display status on the image
        image = draw_text_with_background(image, status_text, (10, 30), font_scale=0.7, text_color=(255, 255, 255), bg_color=status_color)
        
        # Show the output
        cv2.imshow('Student Monitor', image)
        
        # Press 'q' to exit
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
