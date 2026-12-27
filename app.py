
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Page configuration
st.set_page_config(
    page_title="YOLOv12 Ship Detection",
    page_icon="🚢",
    layout="wide"
)

# App title
st.title("🚢 YOLOv12 Ship Detection System")
st.write("Upload a satellite or aerial image to detect ships.")

# Load trained model
@st.cache_resource
def load_model():
    return YOLO("best (2) (1).pt")

model = load_model()

# Confidence setting
confidence = st.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.40,
    step=0.05
)

# Upload image
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "jfif"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Ships", type="primary"):

        with st.spinner("Detecting ships..."):

            results = model.predict(
                source=image,
                conf=confidence,
                iou=0.45,
                device="cpu",
                verbose=False
            )

            result = results[0]
            detected_image = result.plot()
            detected_image = detected_image[:, :, ::-1]

        st.subheader("Detection Results")
        st.image(detected_image, use_container_width=True)

        ship_count = len(result.boxes)

        st.success(f"Detection completed! Ships detected: {ship_count}")

        if ship_count == 0:
            st.info("No ships detected. Try another image or lower the confidence threshold.")
