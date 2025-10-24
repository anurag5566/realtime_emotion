import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque, Counter

# ✅ Load trained emotion model
model = tf.keras.models.load_model("final_emotion_model.h5")

# ✅ Emotion labels (must match your training order)
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# ✅ Emoji map for each emotion
emoji_map = {
    'angry': '😠',
    'disgust': '🤢',
    'fear': '😨',
    'happy': '😊',
    'sad': '😢',
    'surprise': '😮',
    'neutral': '😐'
}

# ✅ Setup Mediapipe Face Detector
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(min_detection_confidence=0.6)

# ✅ Setup webcam
cap = cv2.VideoCapture(0)
cv2.setUseOptimized(True)
cv2.namedWindow("Real-time Emotion Detection 😎", cv2.WINDOW_NORMAL)

# ✅ Buffer for smoother emotion results
buffer = deque(maxlen=10)

print("🎥 Starting webcam... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ✅ Flip for mirror effect (natural webcam feel)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # ✅ Convert for Mediapipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    if results.detections:
        for det in results.detections:
            box = det.location_data.relative_bounding_box
            x1, y1 = int(box.xmin * w), int(box.ymin * h)
            bw, bh = int(box.width * w), int(box.height * h)

            # ✅ Ensure safe bounding box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x1 + bw), min(h, y1 + bh)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # ✅ Preprocess for model
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (48, 48))
            img = np.expand_dims(resized, axis=(0, -1)) / 255.0

            # ✅ Predict emotion
            preds = model.predict(img, verbose=0)[0]
            max_index = np.argmax(preds)
            label = EMOTIONS[max_index]
            confidence = preds[max_index] * 100

            # ✅ Smooth out emotion fluctuations
            buffer.append(label)
            display = Counter(buffer).most_common(1)[0][0]
            emoji = emoji_map.get(display, '')

            # ✅ Draw rectangle + text
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{display} ({confidence:.1f}%)",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2)

            # ✅ Overlay emoji near face
            cv2.putText(frame, emoji, (x2 + 15, y1 + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

    # ✅ Display output
    cv2.imshow("Real-time Emotion Detection 😎", frame)

    # Exit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ✅ Cleanup
cap.release()
cv2.destroyAllWindows()
print("🛑 Program closed successfully.")
