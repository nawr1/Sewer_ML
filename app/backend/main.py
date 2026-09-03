import io
import sys
import torch
from pathlib import Path
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms


BASE_PATH = Path(__file__).resolve().parent.parent.parent
SRC_DIR = BASE_PATH / "src"
MODELS_DIR = BASE_PATH / "models"

sys.path.append(str(SRC_DIR))

try:
    from models.models import build_model
except ImportError:
    print(f"CRITICAL: Ne trouve pas 'src' à l'adresse : {SRC_DIR}")

app = FastAPI(title="Sewer AI Decision Support System")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = ['VA', 'RB', 'OB', 'PF', 'DE', 'FS', 'IS', 'RO', 'IN', 'AF', 'BE', 'FO', 'GR', 'PH', 'PB', 'OS', 'OP', 'OK']


METADATA_DEFAUTS = {
    'VA': {"desc": "Water Level (percentages)", "ciw": 0.0310},
    'RB': {"desc": "Cracks, breaks, and collapses", "ciw": 1.0000},
    'OB': {"desc": "Surface damage", "ciw": 0.5518},
    'PF': {"desc": "Production error", "ciw": 0.2896},
    'DE': {"desc": "Deformation", "ciw": 0.1622},
    'FS': {"desc": "Displaced joint", "ciw": 0.6419},
    'IS': {"desc": "Intruding sealing material", "ciw": 0.1847},
    'RO': {"desc": "Roots", "ciw": 0.3559},
    'IN': {"desc": "Infiltration", "ciw": 0.3131},
    'AF': {"desc": "Settled deposits", "ciw": 0.0811},
    'BE': {"desc": "Attached deposits", "ciw": 0.2275},
    'FO': {"desc": "Obstacle", "ciw": 0.2477},
    'GR': {"desc": "Branch pipe", "ciw": 0.0901},
    'PH': {"desc": "Chiseled connection", "ciw": 0.4167},
    'PB': {"desc": "Drilled connection", "ciw": 0.4167},
    'OS': {"desc": "Lateral reinstatement cuts", "ciw": 0.9009},
    'OP': {"desc": "Connection with transition profile", "ciw": 0.3829},
    'OK': {"desc": "Connection with construction changes", "ciw": 0.4396}
}

MEAN, STD = [0.475, 0.406, 0.333], [0.230, 0.200, 0.170]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_cache = {}

def get_two_stage_models(model_name: str):
    """Charge ou récupère du cache les modèles Stage 1 (Binaire) et Stage 2 (Multi-label)."""
    if model_name in model_cache:
        return model_cache[model_name]

    path_s1 = MODELS_DIR / f"{model_name}_binary_best.pt"
    path_s2 = MODELS_DIR / f"{model_name}_best.pt"

    if not path_s1.exists() or not path_s2.exists():
        raise FileNotFoundError(f"Poids .pt manquants pour {model_name} dans {MODELS_DIR}")

    m1 = build_model(model_name, num_classes=1, pretrained=False)
    m1.load_state_dict(torch.load(path_s1, map_location=DEVICE))
    m1.to(DEVICE).eval()

    m2 = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    m2.load_state_dict(torch.load(path_s2, map_location=DEVICE))
    m2.to(DEVICE).eval()

    model_cache[model_name] = (m1, m2)
    return m1, m2

@app.get("/models")
def get_available_models():
    """Liste les architectures d'IA disponibles."""
    if not MODELS_DIR.exists():
        return {"available_models": []}
    files = [f.name for f in MODELS_DIR.glob("*_best.pt") if "binary" not in f.name]
    return {"available_models": sorted([f.replace("_best.pt", "") for f in files])}

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_type: str = Query("resnet101")):
    """Point d'entrée principal pour l'analyse Two-Stage."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image.")

    try:
        m1, m2 = get_two_stage_models(model_type)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out1 = m1(input_tensor)
        prob_s1 = torch.sigmoid(out1[0] if isinstance(out1, (list, tuple)) else out1).item()
        if prob_s1 < 0.5:
            return {
                "status": "normal",
                "stage1_confidence": round(1 - prob_s1, 4),
                "stage2_done": False,
                "detections": []
            }
        out2 = m2(input_tensor)
        probs_s2 = torch.sigmoid(out2[0] if isinstance(out2, (list, tuple)) else out2)[0].cpu().numpy()

    detections = []
    for i, p in enumerate(probs_s2):
        if p > 0.05: #
            code = CLASS_NAMES[i]
            detections.append({
                "code": code,
                "description": METADATA_DEFAUTS[code]["desc"],
                "probability": round(float(p), 4),
                "ciw": METADATA_DEFAUTS[code]["ciw"]
            })

    return {
        "status": "defect",
        "stage1_confidence": round(prob_s1, 4),
        "stage2_done": True,
        "detections": sorted(detections, key=lambda x: x['probability'], reverse=True)
    }
