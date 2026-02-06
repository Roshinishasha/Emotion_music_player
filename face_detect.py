import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pygame
import os
import random

# -----------------------------
# Step 1: Load emotion model
# -----------------------------
model = load_model(
    'models/fer2013_mini_XCEPTION.119-0.65 (1).hdf5',
    compile=False
)

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

fer_to_your_emotions = {
    'Happy': 'Happy',
    'Sad': 'Sad',
    'Angry': 'Angry',
    'Neutral': 'Neutral',
    'Disgust': 'Angry',
    'Fear': 'Neutral',
    'Surprise': 'Happy'
}

# -----------------------------
# Step 2: Initialize music player
# -----------------------------
pygame.mixer.init()

music_dir = 'music'
emotion_songs = {
    'Happy': [os.path.join(music_dir, 'happy', f) for f in os.listdir(os.path.join(music_dir, 'happy'))],
    'Sad': [os.path.join(music_dir, 'sad', f) for f in os.listdir(os.path.join(music_dir, 'sad'))],
    'Angry': [os.path.join(music_dir, 'angry', f) for f in os.listdir(os.path.join(music_dir, 'angry'))],
    'Neutral': [os.path.join(music_dir, 'neutral', f) for f in os.listdir(os.path.join(music_dir, 'neutral'))],
}

current_emotion = None

# -----------------------------
# Step 3: Load face detector
# -----------------------------
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# -----------------------------
# Step 4: Start webcam
# -----------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        # Preprocess face
        face = cv2.resize(face, (48, 48))
        face = face.astype('float32') / 255.0
        face = np.expand_dims(face, axis=0)
        face = np.expand_dims(face, axis=-1)

        # Predict emotion
        prediction = model.predict(face, verbose=0)
        emotion = emotion_labels[np.argmax(prediction)]
        emotion = fer_to_your_emotions[emotion]

        # -----------------------------
        # Step 5: Play music if emotion changes
        # -----------------------------
        if emotion != current_emotion:
            current_emotion = emotion
            pygame.mixer.music.stop()

            if emotion_songs[emotion]:
                song = random.choice(emotion_songs[emotion])
                pygame.mixer.music.load(song)
                pygame.mixer.music.play()

        # Display
        cv2.putText(frame, emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      (255, 0, 0), 2)

    cv2.imshow('Emotion Music Player', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
