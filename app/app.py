import streamlit as st
import torch
import sys
import os
import pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import transforms


ROOT_DIR = Path(__file__).resolve().parent.parent 
SRC_DIR = ROOT_DIR / "src"
MODELS_DIR = ROOT_DIR / "models"
sys.path.append(str(SRC_DIR))

try:
    from models.models import build_model
except ImportError:
    st.error("Erreur de structure : src/models/models.py introuvable.")

def get_available_models():
    if not MODELS_DIR.exists(): return []
    files = [f.name for f in MODELS_DIR.glob("*_best.pt") if "binary" not in f.name]
    return sorted([f.replace("_best.pt", "") for f in files])

available_models = get_available_models()


st.set_page_config(page_title="AI Inspector", layout="centered")

# --- STYLE CSS (BOUTON FIXÉ) ---
st.markdown("""
    <style>
    /* 1. Fond de page blanc */
    [data-testid="stAppViewContainer"] { background-color: #FFFFFF !important; }
    
    /* 2. BOUTON ANALYSER : Force le fond sombre et le texte BLANC */
    div.stButton > button {
        background-color: #1E293B !important; /* Fond bleu très foncé */
        border: none !important;
        border-radius: 4px !important;
        padding: 10px 25px !important;
        height: auto !important;
        width: auto !important;
    }

    /* Force la couleur blanche sur TOUS les éléments à l'intérieur du bouton */
    div.stButton > button * {
        color: #FFFFFF !important; 
        font-weight: 600 !important;
    }

    /* Effet au survol (un peu plus clair) */
    div.stButton > button:hover {
        background-color: #334155 !important;
        border: none !important;
    }

    /* 3. Cartes de résultats */
    .status-card {
        padding: 20px;
        border-radius: 8px;
        margin-bottom: 20px;
        border: 1px solid #E2E8F0;
        text-align: center;
    }
    .status-ok { background-color: #F0FDF4; border-color: #BBF7D0; color: #166534; }
    .status-defect { background-color: #FEF2F2; border-color: #FECACA; color: #991B1B; }
    
    .metric-val { font-size: 24px; font-weight: bold; }
    .metric-label { font-size: 14px; text-transform: uppercase; letter-spacing: 1px; }

    /* 4. Texte général en noir */
    p, span, label, h3 { color: #1E293B !important; }
    header, footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)


CLASS_NAMES = ['VA', 'RB', 'OB', 'PF', 'DE', 'FS', 'IS', 'RO', 'IN', 'AF', 'BE', 'FO', 'GR', 'PH', 'PB', 'OS', 'OP', 'OK']
MEAN, STD = [0.475, 0.406, 0.333], [0.230, 0.200, 0.170]

@st.cache_resource
def load_two_stage_models(model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1 = build_model(model_name, num_classes=1, pretrained=False)
    m1.load_state_dict(torch.load(MODELS_DIR / f"{model_name}_binary_best.pt", map_location=device))
    m2 = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    m2.load_state_dict(torch.load(MODELS_DIR / f"{model_name}_best.pt", map_location=device))
    return m1.to(device).eval(), m2.to(device).eval(), device

def run_inference(image, m1, m2, device):
    t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    img_t = t(image).unsqueeze(0).to(device)
    with torch.no_grad():
        out1 = m1(img_t)
        p1 = torch.sigmoid(out1[0] if isinstance(out1, (list, tuple)) else out1).item()
        if p1 < 0.5: return None, p1
        out2 = m2(img_t)
        p2 = torch.sigmoid(out2[0] if isinstance(out2, (list, tuple)) else out2)[0].cpu().numpy()
    return p2, p1



if available_models:
    model_type = st.selectbox("Modèle de classification", available_models)
    uploaded_file = st.file_uploader("Image d'inspection", type=["jpg", "png"])

    if uploaded_file:
        img = Image.open(uploaded_file).convert('RGB')
        st.image(img, width="stretch")

        if st.button("Analyser"):
            with st.spinner("Traitement..."):
                m1, m2, device = load_two_stage_models(model_type)
                probs, score_s1 = run_inference(img, m1, m2, device)

                st.markdown("---")
                
                if probs is None:
                    
                    st.markdown(f"""
                        <div class="status-card status-ok">
                            <div class="metric-label">Diagnostic</div>
                            <div class="metric-val">ÉTAT NORMAL</div>
                            <div style="font-size: 12px; margin-top:5px;">Confiance : {(1-score_s1):.1%}</div>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    
                    st.markdown(f"""
                        <div class="status-card status-defect">
                            <div class="metric-label">Diagnostic</div>
                            <div class="metric-val">ANOMALIE DÉTECTÉE</div>
                            <div style="font-size: 12px; margin-top:5px;">Indice de probabilité : {score_s1:.1%}</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    res = [{"Code": CLASS_NAMES[i], "Probabilité": f"{p:.1%}"} for i, p in enumerate(probs) if p > 0.05]
                    if res:
                        st.markdown("### Analyse détaillée")
                        st.table(pd.DataFrame(res))
else:
    st.error("Aucun modèle trouvé.")