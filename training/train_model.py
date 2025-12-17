# training/train_model.py
import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import img_to_array, load_img

# Config
DATASET_DIR = "dataset"
IMG_SIZE = 100

# Préparer les données
X = []
y = []
labels = os.listdir(DATASET_DIR)
labels.sort()  # pour garder un ordre constant
label_dict = {name: idx for idx, name in enumerate(labels)}

for label in labels:
    person_dir = os.path.join(DATASET_DIR, label)
    for img_file in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_file)
        img = load_img(img_path, color_mode='grayscale', target_size=(IMG_SIZE, IMG_SIZE))
        img_array = img_to_array(img) / 255.0  # normalisation
        X.append(img_array)
        y.append(label_dict[label])

X = np.array(X)
y = to_categorical(np.array(y), num_classes=len(labels))

# Créer le modèle CNN
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(len(labels), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Entraîner le modèle
model.fit(X, y, epochs=20, batch_size=16, validation_split=0.1)

# Sauvegarder le modèle
os.makedirs("models", exist_ok=True)
model.save("models/face_recognition_model.h5")
print("[OK] Modèle sauvegardé dans models/face_recognition_model.h5")
