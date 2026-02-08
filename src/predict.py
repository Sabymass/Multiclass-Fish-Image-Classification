import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Config
MODEL_PATH = 'best_fish_model.h5'
IMG_SIZE = (224, 224)

# Explicit Class Labels (aligned with data loader)
CLASS_LABELS = [
    'animal fish', 'animal fish bass', 'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream', 'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet', 'fish sea_food red_sea_bream',
    'fish sea_food sea_bass', 'fish sea_food shrimp',
    'fish sea_food striped_red_mullet', 'fish sea_food trout'
]

def predict_image(img_path):
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    try:
        img = image.load_img(img_path, target_size=IMG_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        model = tf.keras.models.load_model(MODEL_PATH)
        prediction = model.predict(img_array)
        class_idx = np.argmax(prediction)
        confidence = prediction[0][class_idx]
        predicted_label = CLASS_LABELS[class_idx]

        print(f"\nImage: {img_path}")
        print(f"Prediction: {predicted_label}")
        print(f"Confidence: {confidence:.2%}")
        
    except Exception as e:
        print(f"Error processing image: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_image>")
    else:
        predict_image(sys.argv[1])
