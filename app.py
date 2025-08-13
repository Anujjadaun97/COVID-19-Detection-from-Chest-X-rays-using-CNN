import streamlit as st
import numpy as np
import json
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="COVID-19 X-ray Classifier", page_icon="🫁", layout="centered")

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("best_model.keras")  # rename when copying
    with open("label_encoder.json","r") as f:
        classes = json.load(f)['classes']
    return model, classes

st.title("🫁 COVID-19 Detection from Chest X-rays")
st.caption("Educational demo. Not for clinical use.")

uploaded = st.file_uploader("Upload a chest X-ray image", type=["png","jpg","jpeg"])
model, classes = None, None

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Input image", use_column_width=True)

    if st.button("Predict"):
        model, classes = load_artifacts()
        img = image.resize((224,224))
        arr = np.array(img).astype("float32")/255.0
        arr = np.expand_dims(arr, axis=0)
        probs = model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(probs))
        st.subheader(f"Prediction: {classes[idx]}")
        st.write({c: float(f"{p:.4f}") for c,p in zip(classes, probs)})
