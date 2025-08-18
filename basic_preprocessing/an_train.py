import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import joblib

# Load the data
DATA_CSV = "animals_data.csv"
NUM_FRAMES = 30
FEATURES_PER_FRAME = 252  # 126 landmarks + 126 velocity features
NUM_FEATURES = NUM_FRAMES * FEATURES_PER_FRAME

df = pd.read_csv(DATA_CSV)
X = df.drop('label', axis=1).values
y = df['label'].values

# Check class distribution
label_counts = pd.Series(y).value_counts()
print("Class distribution:")
print(label_counts)
min_samples = label_counts.min()
if label_counts.max() > min_samples * 1.5:
    print("Warning: Dataset is imbalanced. Consider balancing the dataset.")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Save the label encoder
joblib.dump(label_encoder, "label_encoder_animals.pkl")
print("Label encoder classes:", label_encoder.classes_)

# Normalize the features and clip extreme values
scaler = StandardScaler()
X = scaler.fit_transform(X)
X = np.clip(X, -1e3, 1e3)
joblib.dump(scaler, "animals_scaler.pkl")

# Check for NaN or inf values
if np.any(np.isnan(X)) or np.any(np.isinf(X)):
    raise ValueError("Input data X contains NaN or inf values.")
if np.any(np.isnan(y_encoded)) or np.any(np.isinf(y_encoded)):
    raise ValueError("Labels y_encoded contain NaN or inf values.")

# Reshape X for LSTM: (samples, timesteps, features)
X = X.reshape(-1, NUM_FRAMES, FEATURES_PER_FRAME)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Check for NaN or inf in train/test splits
if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
    raise ValueError("X_train contains NaN or inf values.")
if np.any(np.isnan(X_test)) or np.any(np.isinf(X_test)):
    raise ValueError("X_test contains NaN or inf values.")

# Build the LSTM model
model = Sequential([
    Input(shape=(NUM_FRAMES, FEATURES_PER_FRAME)),
    LSTM(128, return_sequences=True),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(len(label_encoder.classes_), activation='softmax')
])

# Compile the model with gradient clipping
optimizer = Adam(learning_rate=0.0005, clipnorm=1.0)
model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=100, batch_size=16, validation_data=(X_test, y_test))

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test accuracy: {accuracy:.4f}")

# Save the model
model.save("animals_model.keras")
print("Saved animals_model.keras")