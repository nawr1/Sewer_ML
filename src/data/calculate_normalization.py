import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import FILTERED_CSV, IMAGES_DIR

def calculate_mean_std(csv_file, img_dir, sample_size=None):
    df = pd.read_csv(csv_file)
    filenames = df["Filename"].tolist()

    if sample_size is not None and sample_size < len(filenames):
        rng = np.random.default_rng(42)
        filenames = rng.choice(filenames, size = sample_size, replace = False).tolist()

    img_dir = Path(img_dir)

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    n_pixels = 0

    for filename in tqdm(filenames, desc="Calcul mean/std"):
        img_path = img_dir / filename
        image = cv2.imread(str(img_path))
        if image is None:
            continue  
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype("float32") / 255.0

        channel_sum += image.sum(axis=(0, 1))
        channel_sq_sum += (image ** 2).sum(axis=(0, 1))
        n_pixels += image.shape[0] * image.shape[1]

    mean = channel_sum / n_pixels
    # Var(X) = E[X^2] - E[X]^2
    var = (channel_sq_sum / n_pixels) - (mean ** 2)
    std = np.sqrt(var)

    return mean, std


if __name__ == "__main__":
    # Pour un premier apercu rapide, limite a 5000 images (~quelques minutes).
    # Mets sample_size=None pour calculer sur TOUT ton sous-ensemble filtre.
    mean, std = calculate_mean_std(FILTERED_CSV, IMAGES_DIR, sample_size=5000)

    print("\nResults on dataseet")
    print(f"mean = [{mean[0]:.3f}, {mean[1]:.3f}, {mean[2]:.3f}]")
    print(f"std  = [{std[0]:.3f}, {std[1]:.3f}, {std[2]:.3f}]")