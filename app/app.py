import streamlit as st
import torch
import sys
import os
import pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import transforms

# --- CONFIGURATION ET CHEMINS ---
ROOT_DIR = Path(__file__).resolve().parent.parent 
SRC_DIR = ROOT_DIR / "src"
MODELS_DIR = ROOT_DIR / "models"
sys.path.append(str(SRC_DIR))

try:
    from models.models import build_model
except ImportError:
    st.error("Erreur de structure : src/models/models.py introuvable.")

# --- DÉTECTION AUTOMATIQUE DES MODÈLES DISPONIBLES ---
def get_available_models():
    if not MODELS_DIR.exists():
        return []
    # On cherche les fichiers qui finissent par _best.pt (ex: resnet101_best.pt)
    files = [f.name for f in MODELS_DIR.glob("*_best.pt") if "binary" not in f.name]
    # On extrait juste le nom (ex: resnet101)
    model_names = [f.replace("_best.pt", "") for f in files]
    return sorted(model_names)

available_models = get_available_models()

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="Inspector AI", layout="centered")

# --- STYLE CSS (PROPRE ET DISCRET) ---
st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] { background-color: #FFFFFF !important; }
    * { color: #1E293B !important; }

    /* Cases de sélection et upload */
    div[data-baseweb="select"], div[data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 4px !important;
    }

    /* Bouton Analyser (plus petit et sobre) */
    div.stButton > button {
        background-color: #0F172A !important; /* Noir/Bleu très foncé */
        color: white !important;
        border-radius: 4px !important;
        padding: 8px 20px !important;
        width: auto !important; /* Pas toute la largeur */
        border: none !important;
    }
    
    /* Supprimer les éléments inutiles de Streamlit */
    header, footer {visibility: hidden;}
    
    /* Table style */
    .stTable { border: 1px solid #F1F5F9; }
    </style>
    """, unsafe_allow_html=True)

# --- CONSTANTES ---
CLASS_NAMES = ['VA', 'RB', 'OB', 'PF', 'DE', 'FS', 'IS', 'RO', 'IN', 'AF', 'BE', 'FO', 'GR', 'PH', 'PB', 'OS', 'OP', 'OK']
MEAN, STD = [0.475, 0.406, 0.333], [0.230, 0.200, 0.170]

# --- FONCTIONS ---
@st.cache_resource
def load_two_stage_models(model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path_s1 = MODELS_DIR / f"{model_name}_binary_best.pt"
    path_s2 = MODELS_DIR / f"{model_name}_best.pt"

    m1 = build_model(model_name, num_classes=1, pretrained=False)
    m1.load_state_dict(torch.load(path_s1, map_location=device))
    m1.to(device).eval()

    m2 = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    m2.load_state_dict(torch.load(path_s2, map_location=device))
    m2.to(device).eval()
    return m1, m2, device

def run_inference(image, m1, m2, device):
    t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    img_t = t(image).unsqueeze(0).to(device)
    with torch.no_grad():
        out1 = m1(img_t)
        if isinstance(out1, (list, tuple)): out1 = out1[0]
        p1 = torch.sigmoid(out1).item()
        if p1 < 0.5: return None, p1
        out2 = m2(img_t)
        if isinstance(out2, (list, tuple)): out2 = out2[0]
        p2 = torch.sigmoid(out2)[0].cpu().numpy()
    return p2, p1

# --- INTERFACE ---

if not available_models:
    st.warning("Aucun modèle détecté dans le dossier /models. Veuillez ajouter vos fichiers .pt")
else:
    model_type = st.selectbox("Modèle", available_models)

uploaded_file = st.file_uploader("Image d'inspection", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, width=None, use_container_width=True) # Adapté à la version 2026

    if st.button("Analyser"):
        with st.spinner("Analyse..."):
            m1, m2, device = load_two_stage_models(model_type)
            probs, score_s1 = run_inference(img, m1, m2, device)

            st.markdown("### Résultats")
            if probs is None:
                st.success(f"Statut : Normal (Confiance : {(1-score_s1):.1%})")
            else:
                st.error(f"Statut : Défaut détecté (Confiance : {score_s1:.1%})")
                res = [{"Défaut": CLASS_NAMES[i], "Confiance": f"{p:.1%}"} for i, p in enumerate(probs) if p > 0.05]
                if res:
                    st.table(pd.DataFrame(res))
                else:
                    st.write("Type de défaut non identifié précisément.")