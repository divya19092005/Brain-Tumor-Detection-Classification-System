import streamlit as st
from PIL import Image
import tempfile
from src.predict import predict_image

st.title("🧠 Brain Tumor Detection System")

st.warning("⚠ Upload only MRI brain scan images")

file = st.file_uploader("Upload MRI Image", type=["jpg","png","jpeg"])

if file:

    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded Image")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        img.save(tmp.name, format="JPEG")

        label, conf = predict_image(tmp.name)

    if label == "notumor":
        st.success("✅ No Tumor Detected")
    else:
        st.error("⚠ Tumor Detected")

        st.write(f"Type: {label}")
        st.write(f"Confidence: {conf:.2f}")

        st.progress(int(conf * 100))