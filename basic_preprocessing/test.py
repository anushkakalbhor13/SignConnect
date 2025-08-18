import cv2
import numpy as np
import mediapipe as mp
import joblib

# Load model and encoder
model = joblib.load("gesture_model.pkl")
le = joblib.load("label_encoder.pkl")

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)  # 👈 Flip the frame horizontally

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    gesture = ""  # Default to empty

    row = []
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])
    while len(row) < 126:
        row.append(0.0)

    if len(row) == 126 and any(row):  # Check if there's at least some valid data
        X_input = np.array(row).reshape(1, -1)
        prediction = model.predict(X_input)
        gesture = le.inverse_transform(prediction)[0]

    # Display the gesture (if any)
    if gesture != "":
        cv2.putText(frame, f'Gesture: {gesture}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Live Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
