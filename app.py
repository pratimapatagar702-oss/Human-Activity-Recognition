
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# PREVIOUS MODEL (BEFORE ROBOFLOW)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "har_combined_best.keras"
)

CLASS_PATH = os.path.join(
    BASE_DIR, "models", "har_combined_class_names.json"
)

IMAGE_SIZE = (160, 160)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():
    if not os.path.exists(CLASS_PATH):
        raise FileNotFoundError(f"Class file not found: {CLASS_PATH}")

    with open(CLASS_PATH, "r") as file:
        return json.load(file)


# ---------------- IMAGE PREPROCESSING ----------------

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ---------------- PREDICTION ----------------

def predict_activity(image, model, class_names):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index] * 100
    )

    top_indices = np.argsort(predictions)[::-1][:3]

    return (
        predicted_class,
        confidence,
        predictions,
        top_indices
    )


# ---------------- MAIN APPLICATION ----------------

st.title("🏃 AI-Based Human Activity Recognition System")

st.write(
    "Recognize human activities using image upload "
    "or webcam photo capture."
)

st.divider()


# ---------------- LOAD MODEL ----------------

try:

    model = load_model()

    class_names = load_class_names()

    if len(class_names) != model.output_shape[-1]:

        st.error(
            "Model output and class names do not match. "
            "Please check your model files."
        )

        st.stop()

except Exception as error:

    st.error(f"Error loading model: {error}")

    st.stop()


# ---------------- INPUT METHOD ----------------

input_method = st.radio(
    "Select Input Method",
    ["Upload Image", "Webcam Capture"],
    horizontal=True
)

image = None


# ---------------- IMAGE UPLOAD ----------------

if input_method == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload an activity image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)


# ---------------- WEBCAM CAPTURE ----------------

elif input_method == "Webcam Capture":

    camera_image = st.camera_input(
        "Capture your activity"
    )

    if camera_image is not None:

        image = Image.open(camera_image)


# ---------------- DISPLAY IMAGE ----------------

if image is not None:

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Input Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("Prediction Results")

        with st.spinner("Recognizing activity..."):

            try:

                predicted_class, confidence, predictions, top_indices = (
                    predict_activity(
                        image,
                        model,
                        class_names
                    )
                )

                st.success(
                    "Predicted Activity: "
                    + predicted_class.replace("_", " ").title()
                )

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                st.write("### Top 3 Predictions")

                for index in top_indices:

                    activity = class_names[int(index)]

                    probability = float(
                        predictions[index] * 100
                    )

                    st.write(
                        f"**{activity.replace('_', ' ').title()}** "
                        f"- {probability:.2f}%"
                    )

                    st.progress(
                        min(max(probability / 100, 0.0), 1.0)
                    )

            except Exception as error:

                st.error(
                    f"Prediction error: {error}"
                )


# ---------------- SUPPORTED ACTIVITIES ----------------

st.divider()

st.subheader("Supported Activities")

for i in range(0, len(class_names), 5):

    activities = class_names[i:i + 5]

    st.write(
        " | ".join(
            activity.replace("_", " ").title()
            for activity in activities
        )
    )


# ---------------- MODEL INFORMATION ----------------

with st.expander("Model Information"):

    st.write("**Model:** MobileNetV2")

    st.write("**Input Image Size:** 160 × 160")

    st.write("**Number of Activities:**", len(class_names))

    st.write("**Model File:** har_combined_best.keras")

    st.write("**Dataset:** Previous combined dataset")

    st.write("**Input Methods:** Image Upload and Webcam Capture")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI-Based Human Activity Recognition System"
)
