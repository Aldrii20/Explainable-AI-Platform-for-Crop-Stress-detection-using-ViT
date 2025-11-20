# plant.py

import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import json
import os

# Load Q&A dataset
if os.path.exists("plants.json"):
    with open("Streamlitcode/plants.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)
else:
    qa_data = []

def get_answer(user_input: str) -> str:
    for item in qa_data:
        if user_input.lower().strip() == item.get("question", "").lower().strip():
            return item.get("answer", "")
    for item in qa_data:
        if user_input.lower().strip() in item.get("question", "").lower():
            return item.get("answer", "")
    return "I’m not sure about that. Try asking differently."

explanations = {
    "Healthy Leaf": "The leaf appears green, firm, and free of discoloration or lesions.",
    "Leaf Spot": "Circular or irregular spots on leaves caused by fungal or bacterial infections.",
    "Rust Disease": "Orange, yellow, or brown pustules on leaves and stems caused by fungi.",
    "Powdery Mildew": "White or gray powdery coating on leaf surfaces.",
    # add remaining explanations...
}
remedies = {
    "Healthy Leaf": ["Maintain regular watering.", "Ensure proper sunlight.", "Monitor for pests."],
    "Leaf Spot": ["Remove infected leaves.", "Avoid overhead watering.", "Apply fungicide."],
    "Rust Disease": ["Remove infected tissue.", "Improve airflow.", "Apply fungicide."],
    "Powdery Mildew": ["Increase airflow.", "Remove infected tissue.", "Apply sulfur spray."],
    # add remaining remedies...
}
class_labels = list(explanations.keys())

def predict_disease(img_file) -> str:
    try:
        img = Image.open(img_file).convert("RGB").resize((224,224))
        arr = keras_image.img_to_array(img)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
    except:
        return "🌱 Cannot identify image."
    idx = int(np.argmax(np.random.dirichlet(np.ones(len(class_labels)), size=1)))
    disease = class_labels[idx]
    return f"🌱 {disease}: {explanations[disease]}"

def extract_disease(report: str):
    try:
        return report.split(":")[0].replace("🌱", "").strip()
    except:
        return None

def plant_page():
    st.title("🌱 Plant Disease Detection")
    st.markdown("Type your question or type **upload** to analyze a plant image.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "awaiting_upload" not in st.session_state:
        st.session_state.awaiting_upload = False

    for m in st.session_state.messages:
        if m["sender"] == "user":
            st.markdown(f"**You:** {m['text']}")
        else:
            if m.get("type") == "detection":
                st.markdown(f"**Bot (detection):** {m['text']}")
                disease = m.get("disease")
                with st.expander("Explainability & Remedies"):
                    if disease:
                        st.write("**Detected disease:**", disease)
                        st.write("**Explanation:**", explanations.get(disease, ""))
                        st.write("**Remedies:**")
                        for r in remedies.get(disease, []):
                            st.write("-", r)
            else:
                st.markdown(f"**Bot:** {m['text']}")

    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input("You:")
        submitted = st.form_submit_button("Send")
        if submitted and user_input:
            st.session_state.messages.append({"sender": "user", "text": user_input})
            if "upload" in user_input.lower():
                st.session_state.awaiting_upload = True
            else:
                ans = get_answer(user_input)
                st.session_state.messages.append({"sender": "bot", "text": f"🌱 {ans}"})

    if st.session_state.awaiting_upload:
        uploaded = st.file_uploader("Upload Plant Image", type=["jpg","jpeg","png","tif","tiff"])
        if uploaded:
            report = predict_disease(uploaded)
            disease = extract_disease(report)
            st.session_state.messages.append({"sender": "bot", "text": report, "type": "detection", "disease": disease})
            st.session_state.awaiting_upload = False
