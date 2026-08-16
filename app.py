"""
CIFAR-10 Image Classifier — Streamlit Web App
================================================
A beautiful drag & drop interface for classifying images using
a trained Deep CNN model on CIFAR-10 dataset.

Run with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
from PIL import Image
from predict import predict_image, CLASS_NAMES
import os

# ===== Page Configuration =====
st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ===== Custom CSS for Premium Look =====
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 30%, #24243e 60%, #0f0c29 100%);
    }

    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Title styling */
    .main-title {
        font-family: 'Inter', sans-serif;
        font-size: 42px;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        line-height: 1.2;
    }

    .subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 15px;
        color: #9ca3af;
        text-align: center;
        margin-top: 8px;
        margin-bottom: 24px;
    }

    .badge {
        display: flex;
        justify-content: center;
        margin-bottom: 12px;
    }

    .badge span {
        padding: 6px 16px;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        color: #818cf8;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        font-family: 'Inter', sans-serif;
    }

    /* Class chips */
    .classes-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 8px;
        margin-bottom: 30px;
    }

    .class-chip {
        padding: 5px 14px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        font-size: 12px;
        font-weight: 500;
        color: #9ca3af;
        font-family: 'Inter', sans-serif;
        transition: all 0.3s ease;
    }

    /* Card styling */
    .result-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 30px;
        margin-top: 20px;
        backdrop-filter: blur(20px);
    }

    /* Result text */
    .result-match {
        font-family: 'Inter', sans-serif;
        font-size: 36px;
        font-weight: 800;
        background: linear-gradient(135deg, #34d399, #6ee7b7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }

    .result-no-match {
        font-family: 'Inter', sans-serif;
        font-size: 36px;
        font-weight: 800;
        background: linear-gradient(135deg, #f87171, #fb923c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }

    .confidence-text {
        font-family: 'Inter', sans-serif;
        font-size: 14px;
        color: #9ca3af;
    }

    .confidence-value {
        color: #818cf8;
        font-weight: 700;
    }

    /* Progress bar labels */
    .bar-label {
        font-family: 'Inter', sans-serif;
        font-size: 13px;
        color: #d1d5db;
        font-weight: 500;
    }

    .bar-value {
        font-family: 'Inter', sans-serif;
        font-size: 13px;
        color: #818cf8;
        font-weight: 600;
    }

    /* Upload area styling */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.02);
        border: 2px dashed rgba(99, 102, 241, 0.3);
        border-radius: 16px;
        padding: 20px;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: rgba(99, 102, 241, 0.6);
    }

    /* Streamlit button override */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 32px !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.3) !important;
    }

    .stButton > button:hover {
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.5) !important;
        transform: translateY(-2px);
    }

    /* Divider */
    hr {
        border-color: rgba(255, 255, 255, 0.06) !important;
    }

    /* Footer */
    .footer-text {
        text-align: center;
        font-size: 12px;
        color: #4b5563;
        margin-top: 40px;
        font-family: 'Inter', sans-serif;
    }
</style>
""", unsafe_allow_html=True)


# ===== Header =====
st.markdown('<div class="badge"><span>Deep CNN • TensorFlow</span></div>', unsafe_allow_html=True)
st.markdown('<div class="main-title">CIFAR-10 Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload any image and our AI model will classify it into one of 10 categories — or tell you it doesn\'t match.</div>', unsafe_allow_html=True)

# Class chips
chips_html = '<div class="classes-bar">'
emojis = ["✈️", "🚗", "🐦", "🐱", "🦌", "🐶", "🐸", "🐴", "🚢", "🚛"]
for emoji, name in zip(emojis, CLASS_NAMES):
    chips_html += f'<span class="class-chip">{emoji} {name}</span>'
chips_html += '</div>'
st.markdown(chips_html, unsafe_allow_html=True)


# ===== Check if model exists =====
MODEL_PATH = "cifar10_model.h5"
model_exists = os.path.exists(MODEL_PATH)

if not model_exists:
    st.warning("⚠️ Model file `cifar10_model.h5` not found! Please train the model first by running: `python train.py`")


# ===== File Upload =====
uploaded_file = st.file_uploader(
    "📷 Drop your image here or browse files",
    type=["png", "jpg", "jpeg", "gif", "bmp", "webp", "tiff"],
    help="Supported formats: PNG, JPG, JPEG, GIF, BMP, WEBP, TIFF"
)

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(image, caption=uploaded_file.name, use_container_width=True)

    # Predict button
    if model_exists:
        if st.button("🔍 Classify Image", use_container_width=True):
            with st.spinner("🧠 Analyzing image..."):
                # Reset file pointer before prediction
                uploaded_file.seek(0)
                result = predict_image(uploaded_file)

            # ===== Display Results =====
            st.markdown('<div class="result-card">', unsafe_allow_html=True)

            if result['is_match']:
                st.markdown(f'<div class="result-match">{result["class"]}</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="confidence-text">Confidence: <span class="confidence-value">{result["confidence"]}%</span></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown('<div class="result-no-match">⚠ Not Matching</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="confidence-text">Highest confidence was only <span class="confidence-value">{result["confidence"]}%</span> — below the 60% threshold</div>',
                    unsafe_allow_html=True
                )

            st.markdown('</div>', unsafe_allow_html=True)

            # ===== Probability Bars =====
            st.markdown("---")
            st.markdown("##### 📊 Class Probabilities")

            # Sort predictions by probability (descending)
            sorted_preds = sorted(
                result['all_predictions'].items(),
                key=lambda x: x[1],
                reverse=True
            )

            for class_name, prob in sorted_preds:
                col_label, col_bar, col_val = st.columns([1.2, 4, 0.8])

                with col_label:
                    emoji_map = {
                        "Airplane": "✈️", "Automobile": "🚗", "Bird": "🐦",
                        "Cat": "🐱", "Deer": "🦌", "Dog": "🐶",
                        "Frog": "🐸", "Horse": "🐴", "Ship": "🚢", "Truck": "🚛"
                    }
                    icon = emoji_map.get(class_name, "")
                    st.markdown(f'<div class="bar-label">{icon} {class_name}</div>', unsafe_allow_html=True)

                with col_bar:
                    st.progress(prob / 100)

                with col_val:
                    st.markdown(f'<div class="bar-value">{prob}%</div>', unsafe_allow_html=True)

    else:
        st.error("❌ Cannot predict — model not trained yet. Run `python train.py` first.")


# ===== Footer =====
st.markdown(
    '<div class="footer-text">CIFAR-10 Image Classifier • Deep CNN with ~90% Accuracy • Built with TensorFlow & Streamlit</div>',
    unsafe_allow_html=True
)
