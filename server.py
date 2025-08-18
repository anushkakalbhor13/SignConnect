from flask import Flask, request, jsonify
import pickle
import base64
import numpy as np
import cv2
from sklearn.preprocessing import LabelEncoder
import mediapipe as mp

# Initialize Flask app
app = Flask(__name__)

# Load trained model and label encoder
with open('gesture_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

# Helper to preprocess the incoming image
def preprocess_image(base64_str):
    # Decode base64 string
    encoded_data = base64_str.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Resize to match what you trained on (if needed)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Extract landmarks using MediaPipe
    results = hands.process(img)

    if results.multi_hand_landmarks:
        landmarks = []
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)
        return np.array(landmarks).reshape(1, -1)  # Model expects 2D input
    else:
        return None

# Route to recognize sign
@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.get_json()
    image_data = data['image']
    expected = data.get('expected', None)

    features = preprocess_image(image_data)
    if features is None:
        return jsonify({'predicted': 'None', 'confidence': 0})

    # Predict
    prediction = model.predict(features)
    probabilities = model.predict_proba(features)

    predicted_label = label_encoder.inverse_transform(prediction)[0]
    confidence = np.max(probabilities)

    return jsonify({
        'predicted': predicted_label,
        'confidence': float(confidence)
    })

# Main
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
