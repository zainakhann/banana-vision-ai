import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from model import build_model
from prediction_engine import get_prediction_details

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    model = build_model(num_classes=4, freeze_backbone=True)
    model.load_state_dict(torch.load("models/banana_classifier.pth", map_location=device))
    model = model.to(device)
    model.eval()
    return model

model = load_model()

class_names = ['overripe', 'ripe', 'rotten', 'unripe']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

st.title("🍌 Banana Freshness Classifier")
st.write("Upload a photo of a banana to check its freshness.")

uploaded_file = st.file_uploader("Choose a banana image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    predicted_class = class_names[predicted_idx.item()]
    confidence_value = confidence.item()

    result = get_prediction_details(predicted_class, confidence_value)

    st.subheader(f"Prediction: {result['label'].capitalize()}")
    st.write(f"Confidence: {result['confidence']}%")
    st.write(f"Freshness Score: {result['freshness_score']}/100")
    st.write(f"Recommendation: {result['recommendation']}")

    if "warning" in result:
        st.warning(result["warning"])