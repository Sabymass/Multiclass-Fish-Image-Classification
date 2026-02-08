import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
import pickle
import numpy as np

# Config
IMG_SIZE = (224, 224)
MODEL_PATH = 'best_fish_model.h5'
HISTORY_DIR = 'history'

if not os.path.exists(HISTORY_DIR):
    os.makedirs(HISTORY_DIR)

def create_dummy():
    # create dummy model
    model = Sequential([
        Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        Flatten(),
        Dense(11, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.save(MODEL_PATH)
    print(f"Dummy model saved to {MODEL_PATH}")
    
    # create dummy history
    history = {
        'accuracy': [0.1, 0.5, 0.8],
        'val_accuracy': [0.1, 0.4, 0.7],
        'loss': [2.0, 1.0, 0.5],
        'val_loss': [2.1, 1.1, 0.6]
    }
    
    with open(os.path.join(HISTORY_DIR, 'DummyModel_history.pkl'), 'wb') as f:
        pickle.dump(history, f)
    print(f"Dummy history saved to {HISTORY_DIR}")

if __name__ == "__main__":
    create_dummy()
