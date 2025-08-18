from flask import Flask, request, jsonify
import joblib
import numpy as np
import cv2
import base64
import mediapipe as mp
from flask_cors import CORS
from tensorflow.keras.models import load_model
import tensorflow as tf

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Print TensorFlow version for debugging
print(f"TensorFlow version: {tf.__version__}")

# Load the trained models and label encoders for alphabets
try:
    alphabet_model = joblib.load("gesture_model.pkl")
    alphabet_label_encoder = joblib.load("label_encoder.pkl")
    print("Alphabet model and label encoder loaded successfully")
except Exception as e:
    print(f"Error loading alphabet model or label encoder: {e}")
    raise e

# Load the trained models and label encoders for numbers
try:
    number_model = joblib.load("number_model.pkl")
    number_label_encoder = joblib.load("label_encoder_numbers.pkl")
    print("Number model and label encoder loaded successfully")
    print("Number label encoder classes:", number_label_encoder.classes_)
except Exception as e:
    print(f"Error loading number model or label encoder: {e}")
    raise e

# Load the trained model, label encoder, and scaler for greetings
try:
    greetings_model = load_model("greetings_model.keras")
    greetings_label_encoder = joblib.load("label_encoder_greetings.pkl")
    greetings_scaler = joblib.load("greetings_scaler.pkl")
    print("Greetings model, label encoder, and scaler loaded successfully")
    print("Greetings label encoder classes:", greetings_label_encoder.classes_)
except Exception as e:
    print(f"Error loading greetings model, label encoder, or scaler: {e}")
    raise e

# Load the trained model, label encoder, and scaler for animals
try:
    animals_model = load_model("animals_model.keras")
    animals_label_encoder = joblib.load("label_encoder_animals.pkl")
    animals_scaler = joblib.load("animals_scaler.pkl")
    print("Animals model, label encoder, and scaler loaded successfully")
    print("Animals label encoder classes:", animals_label_encoder.classes_)
except Exception as e:
    print(f"Error loading animals model, label encoder, or scaler: {e}")
    raise e

# Load the trained model, label encoder, and scaler for family
try:
    family_model = load_model("family_model.keras")
    family_label_encoder = joblib.load("label_encoder_family.pkl")
    family_scaler = joblib.load("family_scaler.pkl")
    print("Family model, label encoder, and scaler loaded successfully")
    print("Family label encoder classes:", family_label_encoder.classes_)
except Exception as e:
    print(f"Error loading family model, label encoder, or scaler: {e}")
    raise e

# Load the trained model, label encoder, and scaler for weekdays
try:
    weekdays_model = load_model("weekdays_model.keras")
    weekdays_label_encoder = joblib.load("label_encoder_weekdays.pkl")
    weekdays_scaler = joblib.load("weekdays_scaler.pkl")
    print("Weekdays model, label encoder, and scaler loaded successfully")
    print("Weekdays label encoder classes:", weekdays_label_encoder.classes_)
except Exception as e:
    print(f"Error loading weekdays model, label encoder, or scaler: {e}")
    raise e

# Load the trained model, label encoder, and scaler for polite words
try:
    polite_model = load_model("polite_model.keras")
    polite_label_encoder = joblib.load("label_encoder_polite.pkl")
    polite_scaler = joblib.load("polite_scaler.pkl")
    print("Polite words model, label encoder, and scaler loaded successfully")
    print("Polite label encoder classes:", polite_label_encoder.classes_)
except Exception as e:
    print(f"Error loading polite words model, label encoder, or scaler: {e}")
    raise e

# Load the trained model, label encoder, and scaler for food
try:
    food_model = load_model("food_model.keras")
    food_label_encoder = joblib.load("label_encoder_food.pkl")
    food_scaler = joblib.load("food_scaler.pkl")
    print("Food model, label encoder, and scaler loaded successfully")
    print("Food label encoder classes:", food_label_encoder.classes_)
except Exception as e:
    print(f"Error loading food model, label encoder, or scaler: {e}")
    raise e

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands_static = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3)
hands_dynamic = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.2)

# Helper function to extract landmarks from a frame
def extract_landmarks(frame, hands_processor):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands_processor.process(img_rgb)
    
    if not result.multi_hand_landmarks:
        return None
    
    row = []
    for hand_landmarks in result.multi_hand_landmarks:
        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])
    
    while len(row) < 126:
        row.append(0.0)
    
    if len(row) != 126:
        return None
    
    return np.array(row)

# Helper function for static image processing (for alphabets and numbers)
def process_image_and_extract_landmarks(image_data):
    try:
        if not image_data.startswith('data:image/jpeg;base64,'):
            return None, "Invalid image format: Must be a base64-encoded JPEG"

        encoded_data = image_data.split(',')[1]
        try:
            decoded_data = base64.b64decode(encoded_data)
        except Exception as e:
            return None, f"Base64 decoding failed: {str(e)}"

        nparr = np.frombuffer(decoded_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return None, "Failed to decode image into a valid image format"

        print(f"Image decoded successfully. Shape: {img.shape}")
        landmarks = extract_landmarks(img, hands_static)

        if landmarks is None:
            return None, "No hand landmarks detected"

        print(f"Extracted landmarks: {len(landmarks)} features")
        return landmarks.reshape(1, -1), None
    except Exception as e:
        return None, str(e)

# Helper function to process a sequence of frames (for greetings, animals, family, weekdays, polite, and food)
def process_sequence(frames, scaler):
    NUM_FRAMES = 30
    FEATURES_PER_FRAME = 126  # Raw landmarks only
    VELOCITY_FEATURES = FEATURES_PER_FRAME
    TOTAL_FEATURES_PER_FRAME = FEATURES_PER_FRAME + VELOCITY_FEATURES
    
    if len(frames) != NUM_FRAMES:
        return None, f"Expected {NUM_FRAMES} frames, got {len(frames)}"
    
    sequence = []
    for i, frame in enumerate(frames):
        image_data = frame['image']
        if not image_data.startswith('data:image/jpeg;base64,'):
            return None, f"Invalid image format in frame {i}: Must be a base64-encoded JPEG"
        
        encoded_data = image_data.split(',')[1]
        try:
            decoded_data = base64.b64decode(encoded_data)
        except Exception as e:
            return None, f"Base64 decoding failed in frame {i}: {str(e)}"
        
        nparr = np.frombuffer(decoded_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return None, f"Failed to decode image in frame {i} into a valid image format"
        
        print(f"Frame {i}: Image decoded successfully. Shape: {img.shape}")
        landmarks = extract_landmarks(img, hands_dynamic)
        if landmarks is not None:
            sequence.append(landmarks)
            print(f"Frame {i}: Detected landmarks")
        else:
            sequence.append(np.zeros(FEATURES_PER_FRAME))
            print(f"Frame {i}: No landmarks detected, using zeros")
    
    sequence = np.array(sequence)
    if sequence.shape != (NUM_FRAMES, FEATURES_PER_FRAME):
        return None, f"Invalid sequence shape after processing: {sequence.shape}"
    
    # Compute velocity features
    velocity = np.diff(sequence, axis=0)  # Shape: (29, 126)
    velocity = np.vstack([velocity, velocity[-1, :]])  # Shape: (30, 126)
    
    # Combine raw landmarks and velocity
    combined_sequence = np.hstack([sequence, velocity])  # Shape: (30, 252)
    
    # Flatten and normalize the sequence
    sequence_flat = combined_sequence.reshape(1, -1)
    sequence_normalized = scaler.transform(sequence_flat)
    return sequence_normalized.reshape(1, NUM_FRAMES, TOTAL_FEATURES_PER_FRAME), None

# Endpoint for alphabet prediction
@app.route('/predict', methods=['POST'])
def predict_alphabet():
    print("Received request at /predict (alphabets)")
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            print("Error: No image data provided")
            return jsonify({'prediction': 'None', 'error': 'No image data provided'}), 400

        image_data = data['image']
        X_input, error = process_image_and_extract_landmarks(image_data)

        if error:
            print(f"Error in processing: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        prediction = alphabet_model.predict(X_input)
        label = alphabet_label_encoder.inverse_transform(prediction)[0]
        confidence = 1.0
        if hasattr(alphabet_model, 'predict_proba'):
            probs = alphabet_model.predict_proba(X_input)[0]
            confidence = float(np.max(probs))
            print("Alphabet prediction probabilities:", {alphabet_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Alphabet prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

# Endpoint for number prediction
@app.route('/predict_numbers', methods=['POST'])
def predict_number():
    print("Received request at /predict_numbers")
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            print("Error: No image data provided")
            return jsonify({'prediction': 'None', 'error': 'No image data provided'}), 400

        image_data = data['image']
        X_input, error = process_image_and_extract_landmarks(image_data)

        if error:
            print(f"Error in processing: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        prediction = number_model.predict(X_input)
        label = number_label_encoder.inverse_transform(prediction)[0]
        confidence = 1.0
        if hasattr(number_model, 'predict_proba'):
            probs = number_model.predict_proba(X_input)[0]
            confidence = float(np.max(probs))
            print("Number prediction probabilities:", {number_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Number prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

# Endpoint for greetings prediction
@app.route('/predict_greetings', methods=['POST'])
def predict_greeting():
    print("Received request at /predict_greetings")
    try:
        data = request.get_json()
        if not data or 'frames' not in data:
            print("Error: No frames data provided")
            return jsonify({'prediction': 'None', 'error': 'No frames data provided'}), 400

        frames = data['frames']
        sequence, error = process_sequence(frames, greetings_scaler)

        if error:
            print(f"Error in processing sequence: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        probs = greetings_model.predict(sequence, verbose=0)[0]
        prediction = np.argmax(probs)
        label = greetings_label_encoder.inverse_transform([prediction])[0]
        confidence = float(probs[prediction])
        print("Greetings prediction probabilities:", {greetings_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Greetings prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

# Endpoint for animals prediction
@app.route('/predict_animals', methods=['POST'])
def predict_animal():
    print("Received request at /predict_animals")
    try:
        data = request.get_json()
        if not data or 'frames' not in data:
            print("Error: No frames data provided")
            return jsonify({'prediction': 'None', 'error': 'No frames data provided'}), 400

        frames = data['frames']
        sequence, error = process_sequence(frames, animals_scaler)

        if error:
            print(f"Error in processing sequence: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        probs = animals_model.predict(sequence, verbose=0)[0]
        prediction = np.argmax(probs)
        label = animals_label_encoder.inverse_transform([prediction])[0]
        confidence = float(probs[prediction])
        print("Animals prediction probabilities:", {animals_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Animals prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

# Endpoint for family prediction
@app.route('/predict_family', methods=['POST'])
def predict_family():
    print("Received request at /predict_family")
    try:
        data = request.get_json()
        if not data or 'frames' not in data:
            print("Error: No frames data provided")
            return jsonify({'prediction': 'None', 'error': 'No frames data provided'}), 400

        frames = data['frames']
        sequence, error = process_sequence(frames, family_scaler)

        if error:
            print(f"Error in processing sequence: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        probs = family_model.predict(sequence, verbose=0)[0]
        prediction = np.argmax(probs)
        label = family_label_encoder.inverse_transform([prediction])[0]
        confidence = float(probs[prediction])
        print("Family prediction probabilities:", {family_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Family prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

# Endpoint for weekdays prediction
@app.route('/predict_weekdays', methods=['POST'])
def predict_weekdays():
    print("Received request at /predict_weekdays")
    try:
        data = request.get_json()
        if not data or 'frames' not in data:
            print("Error: No frames data provided")
            return jsonify({'prediction': 'None', 'error': 'No frames data provided'}), 400

        frames = data['frames']
        sequence, error = process_sequence(frames, weekdays_scaler)

        if error:
            print(f"Error in processing sequence: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        probs = weekdays_model.predict(sequence, verbose=0)[0]
        prediction = np.argmax(probs)
        label = weekdays_label_encoder.inverse_transform([prediction])[0]
        confidence = float(probs[prediction])
        print("Weekdays prediction probabilities:", {weekdays_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Weekdays prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

# Endpoint for polite words prediction
@app.route('/predict_polite', methods=['POST'])
def predict_polite():
    print("Received request at /predict_polite")
    try:
        data = request.get_json()
        if not data or 'frames' not in data:
            print("Error: No frames data provided")
            return jsonify({'prediction': 'None', 'error': 'No frames data provided'}), 400

        frames = data['frames']
        sequence, error = process_sequence(frames, polite_scaler)

        if error:
            print(f"Error in processing sequence: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        probs = polite_model.predict(sequence, verbose=0)[0]
        prediction = np.argmax(probs)
        label = polite_label_encoder.inverse_transform([prediction])[0]
        confidence = float(probs[prediction])
        print("Polite words prediction probabilities:", {polite_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Polite words prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

# Endpoint for food prediction
@app.route('/predict_food', methods=['POST'])
def predict_food():
    print("Received request at /predict_food")
    try:
        data = request.get_json()
        if not data or 'frames' not in data:
            print("Error: No frames data provided")
            return jsonify({'prediction': 'None', 'error': 'No frames data provided'}), 400

        frames = data['frames']
        sequence, error = process_sequence(frames, food_scaler)

        if error:
            print(f"Error in processing sequence: {error}")
            return jsonify({'prediction': 'None', 'error': error}), 400

        probs = food_model.predict(sequence, verbose=0)[0]
        prediction = np.argmax(probs)
        label = food_label_encoder.inverse_transform([prediction])[0]
        confidence = float(probs[prediction])
        print("Food prediction probabilities:", {food_label_encoder.inverse_transform([i])[0]: prob for i, prob in enumerate(probs)})
        print(f"Food prediction: {label}, Confidence: {confidence}")
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'prediction': 'None', 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)