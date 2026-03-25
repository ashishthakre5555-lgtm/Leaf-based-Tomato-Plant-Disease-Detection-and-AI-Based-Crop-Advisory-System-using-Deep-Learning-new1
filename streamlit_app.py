import streamlit as st
from PIL import Image, ImageFile
import torch
from torchvision import transforms
from pathlib import Path
import os

from trains import train
from model import load_model
from dotenv import load_dotenv
from openai import OpenAI

# Fix truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Tomato Leaf Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# -------------------------------
# SIDEBAR
# -------------------------------
page = st.sidebar.radio(
    "📖 Menu",
    ["🏠 Introduction", "🧠 Model Training", "📸 Prediction + AI Advisory"]
)

# -------------------------------
# INTRO PAGE
# -------------------------------
if page == "🏠 Introduction":

    st.title("🌿 Tomato Leaf Disease Detection")

    st.markdown("""
    This app uses **Deep Learning (ResNet)** to detect tomato leaf diseases.

    ### ✅ Features:
    - Upload leaf image
    - Get disease prediction
    - Confidence score
    - AI-based advisory

    ### 📌 Pages:
    - 🧠 Model Training
    - 📸 Prediction + AI Advisory
    """)

# -------------------------------
# TRAINING PAGE
# -------------------------------
elif page == "🧠 Model Training":

    st.title("🧠 Train Model")

    model_name = st.selectbox(
        "Select Model",
        ["ResNet-18", "ResNet-50"]
    )

    batch_size = st.number_input("Batch Size", 4, 64, 16)
    epochs = st.number_input("Epochs", 1, 50, 10)

    if st.button("🚀 Start Training"):

        with st.spinner("Training model... please wait"):
            train(model_name, batch_size, epochs)

        st.success("✅ Training Completed!")

# -------------------------------
# PREDICTION + AI ADVISORY PAGE
# -------------------------------
elif page == "📸 Prediction + AI Advisory":

    st.title("📸 Predict + AI Advisory")

    # Load environment variables
    load_dotenv()
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

    # -----------------------------
    # Load Model (cached)
    # -----------------------------
    @st.cache_resource
    def get_model():
        return load_model()

    model, classes = get_model()

    # -----------------------------
    # Image transforms
    # -----------------------------
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # -----------------------------
    # AI advisory data
    # -----------------------------
    disease_info = {
        "early_blight": {
            "desc": "Fungal disease causing brown spots on leaves.",
            "cause": "Alternaria fungus thrives in warm, humid conditions.",
            "prevent": "Crop rotation and removing infected leaves.",
            "treat": "Apply fungicides like Mancozeb."
        },
        "late_blight": {
            "desc": "Dark lesions on leaves and fruit.",
            "cause": "Phytophthora infestans (fungus-like organism).",
            "prevent": "Avoid overhead watering and ensure airflow.",
            "treat": "Use copper-based fungicides."
        },
        "leaf_mold": {
            "desc": "Yellow spots on upper leaf surface.",
            "cause": "High humidity and poor ventilation.",
            "prevent": "Reduce humidity and improve airflow.",
            "treat": "Apply appropriate fungicide."
        },
        "septoria_leaf_spot": {
            "desc": "Small circular spots with dark edges.",
            "cause": "Fungal infection in wet conditions.",
            "prevent": "Remove infected leaves.",
            "treat": "Use fungicides like Chlorothalonil."
        },
        "spider_mites": {
            "desc": "Tiny yellow specks on leaves.",
            "cause": "Mites feeding on plant sap.",
            "prevent": "Maintain humidity.",
            "treat": "Use neem oil or insecticidal soap."
        },
        "target_spot": {
            "desc": "Brown spots with concentric rings.",
            "cause": "Fungal infection.",
            "prevent": "Avoid leaf wetness.",
            "treat": "Apply fungicides."
        },
        "yellow_Leaf_curl_virus": {
            "desc": "Leaves curl and turn yellow.",
            "cause": "Virus spread by whiteflies.",
            "prevent": "Control whiteflies.",
            "treat": "Remove infected plants."
        },
        "bacterial_spot": {
            "desc": "Dark water-soaked spots.",
            "cause": "Bacteria in warm wet conditions.",
            "prevent": "Use disease-free seeds.",
            "treat": "Apply copper sprays."
        },
        "healthy": {
            "desc": "Plant is healthy.",
            "cause": "No disease detected.",
            "prevent": "Maintain good care.",
            "treat": "No treatment needed."
        }
    }

    # -----------------------------
    # Advisory function
    # -----------------------------
    def generate_advisory(disease):

        if disease in disease_info:
            info = disease_info[disease]

            return f"""
    ### 🌱 Advisory for {disease}

    **Description:** {info['desc']}

    **Causes:** {info['cause']}

    **Prevention:** {info['prevent']}

    **Treatment:** {info['treat']}
    """

        else:
            return "No advisory available for this disease."
    # -----------------------------
    # UI
    # -----------------------------
    st.title("🌿 Tomato Leaf Disease Detection")

    file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "png", "jpeg"]
    )

    if file:

        img = Image.open(file).convert("RGB")
        st.image(img, caption="Uploaded Image", width=300)

        # Preprocess
        x = tf(img).unsqueeze(0)

        # Prediction
        with torch.no_grad():
            out = model(x)
            probs = torch.softmax(out, dim=1)[0]

        # Top-1
        top_idx = torch.argmax(probs).item()

        prediction = (
            classes[top_idx]
            if isinstance(classes, list)
            else classes[str(top_idx)]
        )

        confidence = probs[top_idx].item() * 100

        st.success(f"🦠 Prediction: {prediction} ({confidence:.2f}%)")
        st.progress(int(confidence))

        st.caption("⚠️ AI-based prediction. Please confirm with an expert.")

        # -----------------------------
        # Top-3 predictions
        # -----------------------------
        st.subheader("Top Predictions")

        top3 = torch.topk(probs, 3)

        for i in range(3):
            idx = top3.indices[i].item()
            conf = top3.values[i].item() * 100

            label = (
                classes[idx]
                if isinstance(classes, list)
                else classes[str(idx)]
            )

            st.write(f"{label}: {conf:.2f}%")

        # -----------------------------
        # Advisory
        # -----------------------------
        st.subheader("🌱 AI Advisory")

        with st.spinner("Generating advice..."):
            advice = generate_advisory(prediction.lower())
            st.markdown(advice)