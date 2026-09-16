import io
import sys
import torch
import json
from pathlib import Path
from PIL import Image
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms
from pydantic import BaseModel
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

BASE_PATH = Path(__file__).resolve().parent.parent.parent
SRC_DIR = BASE_PATH / "src"
MODELS_DIR = BASE_PATH / "models"
sys.path.append(str(SRC_DIR))

try:
    from models.models import build_model
except ImportError:
    print(f"CRITICAL: Folder 'src' not found at: {SRC_DIR}")

DATABASE_URL = "sqlite:///./sewer_ai.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class UserDB(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    password = Column(String)

class ScanDB(Base):
    __tablename__ = "scans"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, index=True)
    filename = Column(String)
    status = Column(String)
    stage1_confidence = Column(Float)
    confidence = Column(Float)  
    date = Column(DateTime, default=datetime.utcnow)
    detections_json = Column(Text)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

class LoginRequest(BaseModel):
    username: str
    password: str

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CLASS_NAMES = ['VA', 'RB', 'OB', 'PF', 'DE', 'FS', 'IS', 'RO', 'IN', 'AF', 'BE', 'FO', 'GR', 'PH', 'PB', 'OS', 'OP', 'OK']
METADATA_DEFAUTS = {
    'VA': {"desc": "Water Level", "ciw": 0.0310}, 'RB': {"desc": "Cracks/Breaks", "ciw": 1.0},
    'OB': {"desc": "Surface damage", "ciw": 0.5518}, 'PF': {"desc": "Prod. error", "ciw": 0.2896},
    'DE': {"desc": "Deformation", "ciw": 0.1622}, 'FS': {"desc": "Displaced joint", "ciw": 0.6419},
    'IS': {"desc": "Sealing mat.", "ciw": 0.1847}, 'RO': {"desc": "Roots", "ciw": 0.3559},
    'IN': {"desc": "Infiltration", "ciw": 0.3131}, 'AF': {"desc": "Settled dep.", "ciw": 0.0811},
    'BE': {"desc": "Attached dep.", "ciw": 0.2275}, 'FO': {"desc": "Obstacle", "ciw": 0.2477},
    'GR': {"desc": "Branch pipe", "ciw": 0.0901}, 'PH': {"desc": "Chiseled conn.", "ciw": 0.4167},
    'PB': {"desc": "Drilled conn.", "ciw": 0.4167}, 'OS': {"desc": "Lateral cuts", "ciw": 0.9009},
    'OP': {"desc": "Transition prof.", "ciw": 0.3829}, 'OK': {"desc": "Const. changes", "ciw": 0.4396}
}
MEAN, STD = [0.475, 0.406, 0.333], [0.230, 0.200, 0.170]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_cache = {}

def get_models(name):
    if name in model_cache: return model_cache[name]
    m1 = build_model(name, 1, False); m1.load_state_dict(torch.load(MODELS_DIR/f"{name}_binary_best.pt", map_location=DEVICE))
    m2 = build_model(name, 18, False); m2.load_state_dict(torch.load(MODELS_DIR/f"{name}_best.pt", map_location=DEVICE))
    model_cache[name] = (m1.to(DEVICE).eval(), m2.to(DEVICE).eval())
    return model_cache[name]

@app.post("/register")
def register(req: LoginRequest, db: Session = Depends(get_db)):
    if db.query(UserDB).filter(UserDB.username == req.username).first():
        raise HTTPException(400, "User exists")
    db.add(UserDB(username=req.username, password=req.password)); db.commit()
    return {"status": "success"}

@app.post("/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(UserDB).filter(UserDB.username == req.username, UserDB.password == req.password).first()
    if not user: raise HTTPException(401, "Invalid credentials")
    return {"status": "success", "username": user.username}

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_type: str = "resnet101", username: str = None, db: Session = Depends(get_db)):
    m1, m2 = get_models(model_type)
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tensor = tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p1 = torch.sigmoid(m1(tensor)).item()
        stage1_confidence = round(1 - p1, 4)
        combined_confidence = stage1_confidence
        res = {
            "status": "normal",
            "stage1_confidence": stage1_confidence,
            "confidence": combined_confidence,
            "detections": [],
        }
        if p1 >= 0.5:
            p2 = torch.sigmoid(m2(tensor))[0].cpu().numpy()
            dets = [
                {
                    "code": CLASS_NAMES[i],
                    "description": METADATA_DEFAUTS[CLASS_NAMES[i]]["desc"],
                    "probability": round(float(p), 4),
                    "ciw": METADATA_DEFAUTS[CLASS_NAMES[i]]["ciw"],
                }
                for i, p in enumerate(p2) if p > 0.05
            ]
            combined_confidence = round(max((d["probability"] for d in dets), default=p1), 4)
            res.update({
                "status": "defect",
                "stage1_confidence": round(p1, 4),
                "confidence": combined_confidence,
                "detections": dets,
            })
    if username:
        db.add(ScanDB(
            username=username,
            filename=file.filename,
            status=res["status"],
            stage1_confidence=res["stage1_confidence"],
            confidence=res["confidence"],
            detections_json=json.dumps(res["detections"]),
        ))
        db.commit()
    return res

@app.get("/history/{username}")
def history(username: str, db: Session = Depends(get_db)):
    scans = db.query(ScanDB).filter(ScanDB.username == username).order_by(ScanDB.date.desc()).all()
    return [
        {
            "id": s.id,
            "username": s.username,
            "filename": s.filename,
            "status": s.status,
            "stage1_confidence": s.stage1_confidence,
            "confidence": s.confidence,
            "date": s.date,
            "detections": json.loads(s.detections_json) if s.detections_json else []
        }
        for s in scans
    ]

@app.get("/models")
def list_models():
    return {"available_models": sorted(list(set([f.name.replace("_best.pt","").replace("_binary","") for f in MODELS_DIR.glob("*.pt")])))}