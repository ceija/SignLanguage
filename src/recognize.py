import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque, Counter

# Load model
with open("models/rf_model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
text_output = ""

# Queue to store last few predictions for stabilization
pred_queue = deque(maxlen=5)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Collect landmarks
            landmarks = []
            for lm in results.multi_hand_landmarks[0].landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            # Predict
            prediction = model.predict([landmarks])[0]
            pred_queue.append(prediction)

            # Stabilize: choose the most frequent in last 5 frames
            stabilized_pred = Counter(pred_queue).most_common(1)[0][0]

            cv2.putText(frame, f"Gesture: {stabilized_pred}", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Append to text_output if changed
            if len(text_output) == 0 or stabilized_pred != text_output[-1]:
                text_output += stabilized_pred

            cv2.putText(frame, f"Word: {text_output}", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("Sign Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
