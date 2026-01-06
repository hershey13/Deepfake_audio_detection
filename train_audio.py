import os
import numpy as np
import matplotlib

# Use non-GUI backend to avoid freezing
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping
from audio_preprocess import audio_to_melspec
from audio_model import build_audio_model

DATASET_PATH = "datasets/audio"

def load_data(folder):
    X, y = [], []

    real_path = os.path.join(folder, "real")
    fake_path = os.path.join(folder, "fake")

    for file in os.listdir(real_path):
        file_path = os.path.join(real_path, file)
        mel = audio_to_melspec(file_path)
        X.append(mel)
        y.append(0)   # real = 0

    for file in os.listdir(fake_path):
        file_path = os.path.join(fake_path, file)
        mel = audio_to_melspec(file_path)
        X.append(mel)
        y.append(1)   # fake = 1

    return np.array(X), np.array(y)

# Load train & validation sets
X_train, y_train = load_data(os.path.join(DATASET_PATH, "train"))
X_val, y_val = load_data(os.path.join(DATASET_PATH, "valid"))

# Add channel dimension for CNN
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

# Build model
model = build_audio_model(input_shape=X_train.shape[1:])
model.summary()

# Early stopping
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# Train model
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=8,
    validation_data=(X_val, y_val),
    callbacks=[early_stop]
)

# Create output folder
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# Plot Accuracy
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Audio Model Accuracy')
plt.legend()
plt.savefig("plots/audio_accuracy.png")
plt.close()

# Plot Loss
plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Audio Model Loss')
plt.legend()
plt.savefig("plots/audio_loss.png")
plt.close()

# Save trained model in new Keras format
model.save("models/audio_deepfake_model.keras")

print("Audio model trained successfully!")
print("Accuracy graph saved as: plots/audio_accuracy.png")
print("Loss graph saved as: plots/audio_loss.png")
print("Model saved as: models/audio_deepfake_model.keras")
