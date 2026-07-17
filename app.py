import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import sys
import os
import time
import base64
from io import BytesIO
import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BananaVision AI",
    page_icon="🍌",
    layout="wide",
    initial_sidebar_state="collapsed",
)

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from model import build_model
from prediction_engine import get_prediction_details

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Style system
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --bg: #05070D;
    --bg-2: #0B1220;
    --card: #101827;
    --accent: #FFD54A;
    --glow: rgba(255,213,74,.18);
    --text: #FFFFFF;
    --text-soft: #A3AFBF;
    --border: rgba(255,255,255,.08);
}

#MainMenu, footer, header, div[data-testid="stToolbar"], div[data-testid="stDecoration"] {
    visibility: hidden;
    height: 0;
}
.stApp {
    background: radial-gradient(circle at 15% 10%, rgba(255,213,74,.06), transparent 40%),
                radial-gradient(circle at 85% 20%, rgba(90,120,255,.08), transparent 45%),
                radial-gradient(circle at 50% 90%, rgba(255,213,74,.05), transparent 50%),
                var(--bg);
    color: var(--text);
    font-family: 'Inter', sans-serif;
}
.block-container {
    max-width: 1400px;
    margin-left: auto;
    margin-right: auto;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}
* { box-sizing: border-box; }

/* ---------- Hero ---------- */
.badge {
    display: inline-flex;
    gap: 8px;
    align-items: center;
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--text-soft);
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.04em;
    padding: 6px 14px;
    border-radius: 999px;
    margin: 0 auto 1.6rem auto;
}
.badge span.dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 8px var(--accent);
}
.hero-wrap { text-align: center; margin-bottom: 3rem; }
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 4.2rem;
    letter-spacing: -0.02em;
    line-height: 1.05;
    margin: 0;
    background: linear-gradient(180deg, #FFFFFF 0%, #C9D2E0 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-title .accent { color: var(--accent); -webkit-text-fill-color: var(--accent); }
.hero-sub {
    display: block;
    width: 100%;
    max-width: 720px;
    margin: 1.2rem auto 0;
    padding: 0;
    text-align: center !important;
    color: var(--text-soft);
    font-family: 'Inter', sans-serif;
    font-size: 1.08rem;
    line-height: 1.7;
}

/* ---------- Glass card base (static, no hover affordance) ---------- */
.glass {
    background: rgba(16,24,39,0.6);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 20px;
}

/* ---------- Interactive variant — only for elements that actually respond to a click/drop ---------- */
.glass-interactive {
    background: rgba(16,24,39,0.6);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 20px;
    transition: all 0.25s ease;
}
.glass-interactive:hover {
    border-color: rgba(255,213,74,.25);
    box-shadow: 0 8px 32px var(--glow);
    transform: translateY(-2px);
}

/* ---------- Upload zone ---------- */
.upload-icon {
    width: 52px; height: 52px; margin: 0 auto 1rem auto;
    border-radius: 14px;
    background: var(--glow);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem;
}

.upload-block { text-align: center; margin: 0 auto 2rem auto; max-width: 480px; }
.content-wrap { max-width: 900px; margin: 0 auto; }

.upload-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1.15rem;
    color: var(--text);
    margin-bottom: 0.3rem;
}
.upload-hint { color: var(--text-soft); font-size: 0.85rem; }

div[data-testid="stFileUploader"] {
    background: transparent;
    border: none;
}
div[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.02);
    border: 1.5px dashed var(--border);
    border-radius: 16px;
    padding: 1rem;
}
div[data-testid="stFileUploader"] section:hover {
    border-color: var(--accent);
}
div[data-testid="stFileUploaderDropzoneInstructions"] span,
div[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--text-soft) !important;
}

/* ---------- Preview image ---------- */
.preview-wrap { padding: 1rem; margin-bottom: 1.5rem; }
.preview-wrap img {
    border-radius: 14px;
    transition: transform 0.35s ease;
}
.preview-wrap:hover img { transform: scale(1.015); }

.preview-container{
    position:relative;
    width:380px;
    margin:auto;
    border-radius:18px;
    overflow:hidden;
}

.preview-image{
    width:100%;
    display:block;
    border-radius:18px;
}

/* ---------- Scan animation ---------- */
.scan-box {
    position: relative;
    height: 140px;
    border-radius: 16px;
    overflow: hidden;
    background: var(--card);
    border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center;
    margin-bottom: 1rem;
}
.scan-line {
    position: absolute;
    left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    box-shadow: 0 0 12px 2px var(--glow);
    animation: scan 1.4s ease-in-out infinite;
}
@keyframes scan {
    0% { top: 8%; }
    50% { top: 88%; }
    100% { top: 8%; }
}
.scan-text {
    color: var(--text-soft);
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    z-index: 2;
}

/* ---------- Result hero ---------- */
.result-hero { text-align: center; padding: 2.5rem 1.5rem 2rem 1.5rem; margin-bottom: 1.5rem; }
.result-eyebrow {
    color: var(--text-soft);
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.result-label {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 5.2rem;
    letter-spacing: -0.02em;
    line-height: 1;
    color: var(--accent);
    text-shadow: 0 0 40px var(--glow);
    margin: 0.2rem 0 0.4rem 0;
    animation: fadeUp 0.5s ease;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

/* ---------- Circular confidence ring ---------- */
.ring-value {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    fill: var(--text);
}
.ring-caption { font-family: 'Inter', sans-serif; font-size: 0.62rem; fill: var(--text-soft); letter-spacing: 0.08em; }

/* ---------- Metric cards ---------- */
.metric-card {
    padding: 1.3rem 1.4rem;
    min-height: 145px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.metric-icon { font-size: 1.3rem; margin-bottom: 0.6rem; opacity: 0.9; }
.metric-label {
    color: var(--text-soft);
    font-family: 'Inter', sans-serif;
    font-size: 0.75rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1.55rem;
    color: var(--text);
}

/* ---------- AI analysis ---------- */
.analysis-card { padding: 1.8rem 2rem; margin-top: 1.5rem; }
.analysis-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1.05rem;
    color: var(--text);
    margin-bottom: 1rem;
    display: flex; align-items: center; gap: 8px;
}
.analysis-section { margin-bottom: 1.1rem; }
.analysis-section:last-child { margin-bottom: 0; }
.analysis-heading {
    color: var(--accent);
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 0.82rem;
    letter-spacing: 0.03em;
    margin-bottom: 0.25rem;
}
.analysis-body {
    color: var(--text-soft);
    font-family: 'Inter', sans-serif;
    font-size: 0.92rem;
    line-height: 1.6;
}

/* ---------- Empty state ---------- */


/* ---------- Streamlit expander restyle ---------- */
div[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
}
div[data-testid="stExpander"] summary {
    font-family: 'Inter', sans-serif;
    color: var(--text);
}
.scan-overlay{
    position:absolute;
    inset:0;

    background:rgba(0,0,0,.18);

    display:flex;
    justify-content:center;
    align-items:center;

    pointer-events:none;
}

.scan-line{
    position:absolute;

    left:0;
    right:0;

    height:3px;

    background:linear-gradient(
        90deg,
        transparent,
        #FFD54A,
        transparent
    );

    box-shadow:0 0 20px #FFD54A;

    animation:scan 1.5s infinite ease-in-out;
}

.scan-text{
    position:absolute;
    bottom:18px;

    color:white;
    font-weight:600;
    letter-spacing:3px;
    font-size:14px;
}

@keyframes scan{

    0%{
        top:5%;
    }

    50%{
        top:95%;
    }

    100%{
        top:5%;
    }

}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Model + inference setup
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    m = build_model(num_classes=4, freeze_backbone=True)
    m.load_state_dict(torch.load("models/banana_classifier.pth", map_location=device))
    m = m.to(device)
    m.eval()
    return m

model = load_model()
class_names = ['overripe', 'ripe', 'rotten', 'unripe']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# Out-of-distribution check: is this even a banana?
# ---------------------------------------------------------------------------
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

@st.cache_resource
def load_ood_model():
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    m = mobilenet_v2(weights=weights)
    m.eval()
    return m, weights

ood_model, ood_weights = load_ood_model()
ood_transform = ood_weights.transforms()
BANANA_IMAGENET_IDX = 954  # 'banana' in the standard ImageNet label set

def is_likely_banana(image, threshold=0.15):
    tensor = ood_transform(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(ood_model(tensor), dim=1)
    banana_prob = probs[0, BANANA_IMAGENET_IDX].item()
    return banana_prob >= threshold, banana_prob

# ---------------------------------------------------------------------------
# Non-ML presentation helpers (rules layer, not model logic)
# ---------------------------------------------------------------------------
SHELF_LIFE = {
    "unripe": "4-6 days",
    "ripe": "1-2 days",
    "overripe": "Use today",
    "rotten": "0 days",
}

ANALYSIS_COPY = {
    "unripe": {
        "observation": "The peel shows dominant green tones with minimal sugar-spot development, consistent with an early ripening stage.",
        "reasoning": "Color distribution and surface texture align most closely with the unripe class learned during training.",
    },
    "ripe": {
        "observation": "The peel displays uniform yellow coloration with early sugar spotting, the signature profile of peak ripeness.",
        "reasoning": "Color distribution and surface texture align most closely with the ripe class learned during training.",
    },
    "overripe": {
        "observation": "The peel shows heavy brown spotting and softening tones, indicating the fruit has moved past peak ripeness.",
        "reasoning": "Color distribution and surface texture align most closely with the overripe class learned during training.",
    },
    "rotten": {
        "observation": "The peel shows widespread dark discoloration and degraded surface texture, consistent with spoilage.",
        "reasoning": "Color distribution and surface texture align most closely with the rotten class learned during training.",
    },
}

def confidence_ring_svg(pct):
    radius = 52
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1 - pct / 100)
    return f"""
    <svg width="150" height="150" viewBox="0 0 150 150">
        <circle cx="75" cy="75" r="{radius}" stroke="rgba(255,255,255,0.08)" stroke-width="9" fill="none"/>
        <circle cx="75" cy="75" r="{radius}" stroke="#FFD54A" stroke-width="9" fill="none"
                stroke-linecap="round"
                stroke-dasharray="{circumference}" stroke-dashoffset="{offset}"
                transform="rotate(-90 75 75)"
                style="filter: drop-shadow(0 0 6px rgba(255,213,74,.5));"/>
        <text x="75" y="70" text-anchor="middle" class="ring-value">{pct:.0f}%</text>
        <text x="75" y="90" text-anchor="middle" class="ring-caption">CONFIDENCE</text>
    </svg>
    """

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown("""
    <div class="hero-wrap">
        <div class="badge" style="justify-content:center; width:fit-content;">
            <span class="dot"></span> Computer Vision &nbsp;•&nbsp; EfficientNet-B0
        </div>
        <h1 class="hero-title">Banana<span class="accent">Vision</span> AI</h1>
        <div class="hero-sub">
    Upload a photo and get an instant, model-graded ripeness assessment — fine-tuned for precision on real-world fruit imagery.
</div>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.markdown('<div class="upload-block">', unsafe_allow_html=True)
st.markdown("""
    <div class="upload-icon">📤</div>
    <div class="upload-title">Upload a specimen</div>
    <div class="upload-hint">JPG or PNG — analyzed locally by the model</div>
""", unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    img_base64 = base64.b64encode(buffer.getvalue()).decode()

    is_banana, banana_conf = is_likely_banana(image)
    if not is_banana:
        st.markdown("""
            <div class="glass result-hero">
                <div class="result-eyebrow">Prediction</div>
                <div class="result-label" style="font-size:2.2rem;">Not a Banana 🍌🚫</div>
            </div>
        """, unsafe_allow_html=True)
        st.stop()

    st.markdown('<div class="content-wrap">', unsafe_allow_html=True)

    components.html(
f"""
<html>

<style>

body{{
margin:0;
background:transparent;
}}

.preview{{
position:relative;
width:380px;
margin:auto;
overflow:hidden;
border-radius:18px;
}}

.preview img{{
width:100%;
display:block;
}}

.overlay{{
position:absolute;
inset:0;
background:rgba(0,0,0,.20);
transition:opacity .8s;
}}

.overlay.hide{{
opacity:0;
}}

.scan-line{{
position:absolute;
left:0;
right:0;
height:3px;

background:linear-gradient(
90deg,
transparent,
#FFD54A,
transparent
);

box-shadow:0 0 18px #FFD54A;

animation:scan 1.5s ease-in-out infinite;
}}

.scan-text{{
position:absolute;
bottom:18px;
width:100%;
text-align:center;
color:white;
font-weight:600;
letter-spacing:4px;
font-size:14px;
}}

@keyframes scan{{
0%{{top:5%;}}
50%{{top:95%;}}
100%{{top:5%;}}
}}

</style>

<div class="preview">

<img src="data:image/png;base64,{img_base64}">

<div id="overlay" class="overlay">

<div class="scan-line"></div>

<div class="scan-text">
ANALYZING SPECIMEN...
</div>

</div>

</div>

<script>

setTimeout(function(){{
document.getElementById("overlay").classList.add("hide");
}},1500);

</script>

</html>
""",
height=400,
)

    st.markdown('</div>', unsafe_allow_html=True)

    

    start = time.time()
    input_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
    inference_ms = (time.time() - start) * 1000

    predicted_class = class_names[predicted_idx.item()]
    confidence_value = confidence.item()
    result = get_prediction_details(predicted_class, confidence_value)
    

    copy = ANALYSIS_COPY[result["label"]]

    st.markdown(f"""
        <div class="glass result-hero">
            <div class="result-eyebrow">Prediction</div>
            <div class="result-label">{result['label'].upper()}</div>
        </div>
    """, unsafe_allow_html=True)

    ring_col, metrics_col = st.columns([0.8, 2], gap="medium")
    with ring_col:
        st.markdown(f'''
    <div class="glass" style="
        padding:1.2rem;
        min-height:318px;
        display:flex;
        justify-content:center;
        align-items:center;
    ">
        {confidence_ring_svg(result["confidence"])}
    </div>
    ''', unsafe_allow_html=True)

    with metrics_col:
        m1, m2 = st.columns(2, gap="medium")
        with m1:
            st.markdown(f"""
                <div class="glass metric-card">
                    <div class="metric-icon">🌡️</div>
                    <div class="metric-label">Freshness Score</div>
                    <div class="metric-value">{result['freshness_score']}/100</div>
                </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
                <div class="glass metric-card">
                    <div class="metric-icon">⏳</div>
                    <div class="metric-label">Est. Shelf Life</div>
                    <div class="metric-value">{SHELF_LIFE[result['label']]}</div>
                </div>
            """, unsafe_allow_html=True)
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        m3, m4 = st.columns(2, gap="medium")
        with m3:
            st.markdown(f"""
                <div class="glass metric-card">
                    <div class="metric-icon">⚡</div>
                    <div class="metric-label">Inference Time</div>
                    <div class="metric-value">{inference_ms:.0f} ms</div>
                </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
                <div class="glass metric-card">
                    <div class="metric-icon">🧠</div>
                    <div class="metric-label">Model</div>
                    <div class="metric-value" style="font-size:1.1rem;">EfficientNet-B0</div>
                </div>
            """, unsafe_allow_html=True)

    warning_html = ""
    if "warning" in result:
        warning_html = f"""
            <div class="analysis-section">
                <div class="analysis-heading" style="color:#FF8A65;">⚠ Low Confidence Notice</div>
                <div class="analysis-body">{result['warning']}</div>
            </div>
        """

    st.markdown(f"""
        <div class="glass analysis-card">
            <div class="analysis-title">✦ AI Analysis</div>
            <div class="analysis-section">
                <div class="analysis-heading">Observation</div>
                <div class="analysis-body">{copy['observation']}</div>
            </div>
            <div class="analysis-section">
                <div class="analysis-heading">Recommendation</div>
                <div class="analysis-body">{result['recommendation']}</div>
            </div>
            <div class="analysis-section">
                <div class="analysis-heading">Prediction Reasoning</div>
                <div class="analysis-body">{copy['reasoning']}</div>
            </div>
            {warning_html}
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    with st.expander("Technical Details"):
        st.markdown(f"""
            - **Model:** EfficientNet-B0 (transfer learning, frozen backbone)
            - **Input Size:** 224 × 224
            - **Classes:** 4 (unripe, ripe, overripe, rotten)
            - **Device:** {str(device).upper()}
            - **Confidence:** {result['confidence']}%
            - **Inference Time:** {inference_ms:.1f} ms
        """)

    st.markdown('</div>', unsafe_allow_html=True)