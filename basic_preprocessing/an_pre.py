import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from pathlib import Path
import os

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.2)

# Define paths and parameters
DATA_DIR = Path("D/animals")
OUTPUT_CSV = "animals_data.csv"
NUM_FRAMES = 30
FEATURES_PER_FRAME = 126  # 21 landmarks * 3 coordinates (x, y, z) * 2 hands
VELOCITY_FEATURES = FEATURES_PER_FRAME
TOTAL_FEATURES_PER_FRAME = FEATURES_PER_FRAME + VELOCITY_FEATURES

# Function to extract landmarks from a frame
def extract_landmarks(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    
    if not result.multi_hand_landmarks:
        return None
    
    row = []
    for hand_landmarks in result.multi_hand_landmarks:
        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])
    
    while len(row) < FEATURES_PER_FRAME:
        row.append(0.0)
    
    if len(row) != FEATURES_PER_FRAME:
        return None
    
    return np.array(row)

# Process each video
data = []
labels = []

for gesture_dir in DATA_DIR.iterdir():
    if not gesture_dir.is_dir():
        continue
    gesture = gesture_dir.name
    print(f"Processing videos for {gesture}...")
    
    for video_path in gesture_dir.glob("*.mp4"):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Could not open video: {video_path}")
            continue
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < NUM_FRAMES:
            print(f"Video too short: {video_path}, {total_frames} frames")
            cap.release()
            continue
        
        step = total_frames // NUM_FRAMES
        frame_indices = [i * step for i in range(NUM_FRAMES)]
        
        sequence = []
        frame_count = 0
        idx = 0
        
        while cap.isOpened() and idx < len(frame_indices):
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count == frame_indices[idx]:
                landmarks = extract_landmarks(frame)
                if landmarks is not None:
                    sequence.append(landmarks)
                else:
                    sequence.append(np.zeros(FEATURES_PER_FRAME))
                idx += 1
            frame_count += 1
        
        cap.release()
        
        if len(sequence) != NUM_FRAMES:
            print(f"Skipping video {video_path}: Could not extract 30 frames")
            continue
        
        # Compute velocity features
        sequence = np.array(sequence)
        velocity = np.diff(sequence, axis=0)  # Shape: (29, 126)
        velocity = np.vstack([velocity, velocity[-1, :]])  # Shape: (30, 126)
        
        # Combine raw landmarks and velocity
        combined_sequence = np.hstack([sequence, velocity])  # Shape: (30, 252)
        combined_sequence = combined_sequence.flatten()  # Shape: (30 * 252 = 7560)
        
        data.append(combined_sequence)
        labels.append(gesture)

# Save to CSV
if data:
    columns = [f"feature_{i}" for i in range(NUM_FRAMES * TOTAL_FEATURES_PER_FRAME)]
    df = pd.DataFrame(data, columns=columns)
    df['label'] = labels
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved dataset to {OUTPUT_CSV} with {len(data)} samples")
else:
    print("No data to save. Check video files and hand detection.")