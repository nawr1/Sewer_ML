import streamlit as st
import torch
import sys
import os
from pathlib import Path
from PIL import Image
from torchvision import transforms

# 1. GESTION DES CHEMINS (Pour trouver le dossier 'src')
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
sys.path.append(str(SRC_DIR))

# Import de ton constructeur de modèle
try:
    from models.models import build_model
except ImportError:
    st.error("Impossible de trouver 'models.py' dans src/models/. Vérifiez votre structure de dossiers.")

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Flybotix AI Inspector",
    page_icon="🔍",
    layout="centered"
)

# --- STYLE CSS (Design épuré, Carte blanche, Fond gris clair) ---
st.markdown("""
    <style>
    /* Fond de l'application */
    .stApp {
        background-color: #F8FAFC;
    }
    
    /* Conteneur principal (la carte blanche) */
    .main-card {
        background-color: #FFFFFF;
        padding: 40px;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.05);
        border: 1px solid #E2E8F0;
        margin-top: 20px;
    }
    
    /* Titres */
    h1 {
        color: #1E293B;
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        text-align: center;
        margin-bottom: 10px;
    }
    
    .subtitle {
        color: #64748B;
        text-align: center;
        margin-bottom: 30px;
    }

    /* Style du bouton d'analyse */
    .stButton>button {
        width: 100%;
        background-color: #3B82F6;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 15px;
        font-weight: bold;
        font-size: 16px;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #2563EB;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    
    /* Barre de progression personnalisée */
    .stProgress > div > div > div > div {
        background-color: #3B82F6;
    }
    </style>
    """, unsafe_allow_html=True)

# --- CONSTANTES ---
# L'ordre exact de tes 18 classes (de VA à OK)
CLASS_NAMES = [
    "VA: Water Level",
    "RB: Cracks, breaks, and collapses",
    "OB: Surface damage",
    "PF: Production error",
    "DE: Deformation",
    "FS: Displaced joint",
    "IS: Intruding sealing material",
    "RO: Roots",
    "IN: Infiltration",
    "AF: Settled deposits",
    "BE: Attached deposits",
    "FO: Obstacle",
    "GR: Branch pipe",
    "PH: Chiseled connection",
    "PB: Drilled connection",
    "OS: Lateral reinstatement cuts",
    "OP: Connection with transition profile",
    "OK: Connection with construction changes"
]

# Normalisation calculée sur ton dataset Sewer-ML
MEAN = [0.475, 0.406, 0.333]
STD = [0.230, 0.200, 0.170]

# --- FONCTIONS TECHNIQUES ---

@st.cache_resource
def load_trained_model(model_name, checkpoint_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Initialisation de l'architecture (18 classes)
    model = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    
    # Chargement des poids sauvegardés
    if not os.path.exists(checkpoint_path):
        return None, device
        
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device

def run_inference(image, model, device):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    input_tensor = preprocess(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        if isinstance(output, (list, tuple)):
            output = output[0]
        # Multi-label : Sigmoid pour obtenir les probabilités par classe
        probs = torch.sigmoid(output)[0].cpu().numpy()
    return probs

# --- INTERFACE UTILISATEUR ---

st.markdown("<h1>Flybotix Inspection AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Sewer Infrastructure Defect Classification PoC</p>", unsafe_allow_html=True)

with st.container():
    # Début de la carte blanche
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    
    # 1. Sélection du modèle
    model_type = st.selectbox("Sélectionner l'architecture du modèle", ["resnet101", "yolov8_cls", "tresnet"])
    
    # 2. Zone de dépôt d'image
    uploaded_file = st.file_uploader("Glissez-déposez une image d'inspection", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Affichage de l'image chargée
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, use_column_width=True, caption="Image source")
        
        # 3. Bouton d'analyse
        if st.button("Lancer le diagnostic"):
            checkpoint_path = ROOT_DIR / "models" / f"{model_type}_best.pt"
            
            with st.spinner("Analyse des défauts par l'IA..."):
                model, device = load_trained_model(model_type, str(checkpoint_path))
                
                if model is None:
                    st.error(f"Erreur : Le fichier de poids `{model_type}_best.pt` est introuvable dans le dossier /models.")
                else:
                    probabilities = run_inference(image, model, device)
                    
                    st.markdown("---")
                    st.subheader("Rapport d'inspection")
                    
                    # On affiche les classes détectées (seuil > 15%)
                    found_something = False
                    for i, prob in enumerate(probabilities):
                        if prob > 0.15: # Seuil de détection ajustable
                            found_something = True
                            col_name, col_val = st.columns([2, 3])
                            with col_name:
                                st.markdown(f"**{CLASS_NAMES[i]}**")
                            with col_val:
                                st.progress(float(prob))
                                st.caption(f"Confiance : {prob:.1%}")
                    
                    if not found_something:
                        st.success("Aucun défaut structurel majeur détecté.")

    # Fin de la carte blanche
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("<br><p style='text-align: center; color: #94A3B8; font-size: 0.8em;'>Flybotix PoC Application • Supervisor: Omar El Ghati</p>", unsafe_allow_html=True)