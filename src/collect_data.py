import cv2
import mediapipe as mp
import numpy as np
import os

# Setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
DATA_DIR = "data"

# New gestures
gestures = ["hello", "thankyou", "yes", "no", "iloveyou"]

# Map number keys to gestures (1-5)
key_map = {
    "1": "hello",
    "2": "thankyou",
    "3": "yes",
    "4": "no",
    "5": "iloveyou"
}

# Create directories
for gesture in gestures:
    os.makedirs(os.path.join(DATA_DIR, gesture), exist_ok=True)

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Cannot read from camera. Exiting.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # Draw landmarks if detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Overlay instructions and mapping
        instr = "Press 1..5 to save sample, q to quit"
        cv2.putText(frame, instr, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        y0 = 60
        for i, (k, label) in enumerate(key_map.items()):
            txt = f"{k}: {label} ({len(os.listdir(os.path.join(DATA_DIR, label)))})"
            cv2.putText(frame, txt, (10, y0 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

        cv2.imshow("Collect Data", frame)
        key = cv2.waitKey(1) & 0xFF  # mask for safety

        # Save if a mapped key pressed
        if chr(key) in key_map:
            label = key_map[chr(key)]
            if not results.multi_hand_landmarks:
                print("No hand detected — sample not saved. Show your hand clearly to the camera and try again.")
            else:
                # Collect x,y for all landmarks of first detected hand
                landmarks = []
                for lm in results.multi_hand_landmarks[0].landmark:
                    landmarks.append(lm.x)
                    landmarks.append(lm.y)

                # Determine filename using current count in folder
                folder = os.path.join(DATA_DIR, label)
                count = len([name for name in os.listdir(folder) if name.endswith(".npy")])
                filepath = os.path.join(folder, f"{count}.npy")
                np.save(filepath, np.array(landmarks))
                print(f"Saved {label} sample -> {filepath}")

        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
