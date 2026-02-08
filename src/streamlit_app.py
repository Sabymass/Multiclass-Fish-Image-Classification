import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# Config
MODEL_PATH = 'best_fish_model.h5'
IMG_SIZE = (224, 224)

# Explicit Class Labels (aligned with data loader logic)
# We should ideally load this from a file, but for now we list them alphabetically as flow_from_directory does
CLASS_LABELS = [
    'animal fish', 'animal fish bass', 'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream', 'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet', 'fish sea_food red_sea_bream',
    'fish sea_food sea_bass', 'fish sea_food shrimp',
    'fish sea_food striped_red_mullet', 'fish sea_food trout'
]

st.set_page_config(page_title="Fish Classifier", page_icon="🐟")

st.title("🐟 Fish Image Classification")
st.write("Upload an image of a fish to classify its species.")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

if model is None:
    st.error(f"Model not found at {MODEL_PATH}. Please train the model first.")
else:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption='Uploaded Image', use_column_width=True)
            except Exception as e:
                st.error(f"Error opening image: {e}")

        with col2:
            st.write("Classifying...")
            
            # Preprocess
            img = image.resize(IMG_SIZE)
            img_array = np.array(img)
            img_array = img_array / 255.0
            if img_array.shape[-1] != 3:
                # Handle images that might be RGBA or Grayscale
                 img_array = img_array[..., :3] # Drop alpha
                 if len(img_array.shape) == 2: # Grayscale
                     img_array = np.stack((img_array,)*3, axis=-1)
            
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            prediction = model.predict(img_array)
            class_idx = np.argmax(prediction)
            confidence = prediction[0][class_idx]
            predicted_label = CLASS_LABELS[class_idx]

            st.success(f"Prediction: **{predicted_label}**")
            st.info(f"Confidence: **{confidence:.2%}**")

            # Show probabilities for top 3
            st.write("Top 3 Predictions:")
            top_3_indices = np.argsort(prediction[0])[-3:][::-1]
            for i in top_3_indices:
                st.write(f"- {CLASS_LABELS[i]}: {prediction[0][i]:.2%}")
