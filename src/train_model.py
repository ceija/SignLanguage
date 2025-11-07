import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

DATA_DIR = "data"
gestures = os.listdir(DATA_DIR)

X, y = [], []

# Load all .npy files
for gesture in gestures:
    files = os.listdir(os.path.join(DATA_DIR, gesture))
    for file in files:
        landmarks = np.load(os.path.join(DATA_DIR, gesture, file))
        X.append(landmarks)
        y.append(gesture)

X = np.array(X)
y = np.array(y)

# Train RandomForest
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# Save the trained model
os.makedirs("models", exist_ok=True)
with open("models/rf_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as models/rf_model.pkl")
