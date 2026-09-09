import pandas as pd
import cv2
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CSV_PATH = BASE_DIR / "data" / "filter" / "full" / "train_split_defect_only.csv"
IMG_DIR = BASE_DIR / "data" / "images"
OUTPUT_DIR = BASE_DIR / "figures" / "annexe"
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv(CSV_PATH)

defect_cols = ['VA','RB','OB','PF','DE','FS','IS','RO','IN','AF','BE','FO','GR','PH','PB','OS','OP','OK']

for col in defect_cols:
    sample = df[df[col] == 1].head(1)
    
    if not sample.empty:
        img_name = sample.iloc[0]['Filename']
        img_full_path = IMG_DIR / img_name
        img = cv2.imread(str(img_full_path))
        
        if img is not None:
            output_path = OUTPUT_DIR / f"{col}.jpg"
            cv2.imwrite(str(output_path), img)
            print(f"Image extraite pour {col}")
        else:
            print(f"Impossible de lire l'image : {img_full_path}")
    else:
        print(f"Aucun exemple trouvé pour le défaut : {col}")

print(f"\nLes images sont dans : {OUTPUT_DIR}")