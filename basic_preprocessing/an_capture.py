import cv2
import os
import time
from pathlib import Path

# Define the gestures and dataset directory
GESTURES = ["Cat", "Dog","Elephant","Gorilla", "Horse","Kangaroo","Monkey", "Rabbit","Rat","Wolf"]
DATA_DIR = Path("D/animals")
VIDEO_DURATION = 3  # seconds
FPS = 10  # frames per second
TOTAL_FRAMES = VIDEO_DURATION * FPS  # 30 frames
DELAY_BETWEEN_VIDEOS = 3  # seconds delay between automatic recordings

# Create directories for each gesture
for gesture in GESTURES:
    gesture_dir = DATA_DIR / gesture
    gesture_dir.mkdir(parents=True, exist_ok=True)

# Initialize the webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Function to record a video for a specific gesture
def record_video(gesture, video_num, auto_record=False):
    output_path = DATA_DIR / gesture / f"video{video_num}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, FPS, (640, 480))
    
    if auto_record:
        print(f"Recording video {video_num} for {gesture}. Starting in {DELAY_BETWEEN_VIDEOS} seconds (press 'q' to quit)...")
        start_time = time.time()
        while time.time() - start_time < DELAY_BETWEEN_VIDEOS:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break
            cv2.putText(frame, f"Recording {gesture} (Video {video_num}) in {int(DELAY_BETWEEN_VIDEOS - (time.time() - start_time))}s", 
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Webcam", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Recording cancelled.")
                out.release()
                cv2.destroyAllWindows()
                return False
    else:
        print(f"Recording video {video_num} for {gesture}. Press 'r' to start recording, 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break
            
            cv2.putText(frame, f"Press 'r' to record {gesture} (Video {video_num})", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Webcam", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):
                break
            elif key == ord('q'):
                print("Recording cancelled.")
                out.release()
                cv2.destroyAllWindows()
                return False
    
    # Start recording
    print("Recording started...")
    start_time = time.time()
    frame_count = 0
    
    while frame_count < TOTAL_FRAMES:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame during recording.")
            break
        
        out.write(frame)
        cv2.putText(frame, f"Recording {gesture} (Frame {frame_count+1}/{TOTAL_FRAMES})", 
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Webcam", frame)
        frame_count += 1
        cv2.waitKey(int(1000 / FPS))  # Maintain FPS
        
        if time.time() - start_time > VIDEO_DURATION + 1:
            break
    
    print(f"Finished recording video {video_num} for {gesture}")
    out.release()
    cv2.destroyAllWindows()
    return True

# Ask user for recording mode
print("Choose recording mode:")
print("1. Manual (press 'r' to record each video)")
print("2. Automatic (records videos automatically with a delay)")
mode = input("Enter 1 or 2: ").strip()

AUTO_RECORD = (mode == "2")

# Main loop to record videos for each gesture
for gesture in GESTURES:
    print(f"\nPreparing to record videos for {gesture}...")
    video_num = len(list((DATA_DIR / gesture).glob("*.mp4"))) + 1
    
    while video_num <= 50:  # Record 50 videos per gesture
        if not record_video(gesture, video_num, auto_record=AUTO_RECORD):
            break
        video_num += 1

# Release the webcam
cap.release()
cv2.destroyAllWindows()
print("Video capture completed.")