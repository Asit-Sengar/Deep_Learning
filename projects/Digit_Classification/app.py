
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

st.title("🔢 Handwritten Digit Recognition")
st.write(
    "Upload an image of a handwritten digit (0–9), "
    "and the model will predict the digit."
)

# -----------------------------
# Load Trained Model
# -----------------------------


@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().with_name("model.keras")
    return tf.keras.models.load_model(model_path, compile=False)


try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# -----------------------------
# Image Preprocessing
# -----------------------------


def preprocess_image(image):

    # Convert image to grayscale
    image = image.convert("L")

    # Improve image contrast
    image = ImageOps.autocontrast(image)

    # Convert image to numpy array
    img_array = np.array(image)

    # Invert image if background is white
    if np.mean(img_array) > 127:
        img_array = 255 - img_array

    # Convert back to PIL image
    image = Image.fromarray(img_array)

    # Resize image to 28x28
    image = image.resize((28, 28))

    # Normalize pixel values between 0 and 1
    img_array = np.array(image) / 255.0

    # Reshape for model input
    img_array = img_array.reshape(1, 28, 28)

    return img_array


# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Open uploaded image
    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")
    st.image(image, width=200)

    # Preprocess image
    processed_image = preprocess_image(image)

    # Display processed image
    st.subheader("Processed Image (28 × 28)")

    st.image(
        processed_image[0],
        width=200,
        clamp=True
    )

    # -----------------------------
    # Make Prediction
    # -----------------------------
    if st.button("Predict Digit"):

        predictions = model.predict(processed_image)

        predicted_digit = np.argmax(predictions[0])

        confidence = np.max(predictions[0]) * 100

        st.success(f"Predicted Digit: {predicted_digit}")

        st.write(f"Confidence: {confidence:.2f}%")

        # -----------------------------
        # Display Prediction Probabilities
        # -----------------------------
        st.subheader("Prediction Probabilities")

        fig, ax = plt.subplots()

        ax.bar(
            range(10),
            predictions[0]
        )

        ax.set_xlabel("Digits")
        ax.set_ylabel("Probability")
        ax.set_xticks(range(10))
        ax.set_title("Model Prediction Probabilities")

        st.pyplot(fig)
