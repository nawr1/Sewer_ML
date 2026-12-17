# Sewer-ML : détection des défauts de canalisations d’assainissement

Classification multi-étiquettes d’images d’inspection de canalisations (jeu de données [Sewer-ML](https://arxiv.org/pdf/2103.10895)) avec PyTorch. Projet réalisé pendant un stage Data Scientist chez Computix Consulting.

## Approche en deux étapes

1. **Étape 1** : classification binaire, l’image contient-elle un défaut ?
2. **Étape 2** : classification multi-étiquettes parmi 18 classes, appliquée aux images jugées défectueuses.

Le déséquilibre des classes est traité par une pondération dans la fonction de perte (`BCEWithLogitsLoss`, `pos_weight`).

## Résultats

| Modèle | F2-CIW | F1-Normal |
|---|---|---|
| ResNet-101 | 0,6009 | 0,8671 |
| YOLOv8l-cls | 0,5567 | 0,8481 |

- **F2-CIW** : score F2 pondéré selon l’importance de chaque classe de défaut.
- **F1-Normal** : score F1 sur les images sans défaut.

## Structure du projet

```
src/
  data/        préparation et découpage des données
  models/      ResNet-101, TResNet, YOLOv8l-cls
  metrics/     métriques F2-CIW et F1-Normal
  training/    entraînement et évaluation en deux étapes
  notebooks/   analyse exploratoire
app/
  backend/     API FastAPI (prédiction, historique)
  frontend/    interface React
```

## Installation

```bash
git clone https://github.com/nawr1/Sewer_ML.git
cd Sewer_ML
pip install torch torchvision pandas numpy scikit-learn opencv-python pillow tqdm
pip install timm ultralytics   # pour TResNet et YOLOv8
```

Les images ne sont pas incluses dans le dépôt. Placez-les dans `data/images/`.

## Entraînement

```bash
# Étape 1 : défaut ou normal
python src/training/train.py --binary \
  --train_csv data/filter/full/train_split.csv \
  --valid_csv data/filter/full/valid_split.csv

# Étape 2 : type de défaut
python src/training/train.py \
  --train_csv data/filter/full/train_split_defect_only.csv \
  --valid_csv data/filter/full/valid_split_defect_only.csv
```

Ajoutez `--model yolov8_cls` pour YOLOv8, ou `--quick` pour un test rapide.

## Évaluation en deux étapes

```bash
python src/training/two_stage_eval.py
```

## API

```bash
pip install fastapi "uvicorn[standard]" python-multipart sqlalchemy
cd app/backend
uvicorn main:app --reload
```

Les poids entraînés (`models/*.pt`) ne sont pas versionnés : entraînez les modèles avant de lancer l’API.
