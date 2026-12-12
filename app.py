
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="AgriNova - Crop Disease Detection",
    page_icon="🌱",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "crop_disease_model.keras",
        compile=False
    )

@st.cache_data
def load_classes():
    with open("class_names.json", "r") as f:
        return json.load(f)

st.title("🌱 AgriNova")
st.subheader("AI-Based Tomato Leaf Disease Detection")

st.write(
    "Upload a tomato leaf image to identify whether "
    "the plant is healthy or affected by a disease."
)

uploaded_file = st.file_uploader(
    "Upload a tomato leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf", use_container_width=True)

    if st.button("Detect Disease"):
        with st.spinner("Analyzing leaf image..."):
            model = load_model()
            class_names = load_classes()

            image = image.resize((160, 160))
            image_array = np.array(image).astype("float32") / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(image_array)
            predicted_index = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_index]) * 100

            st.success("Detection Completed!")

            st.subheader("Prediction")
            st.write(f"**Disease:** {class_names[predicted_index]}")
            st.write(f"**Confidence:** {confidence:.2f}%")
