import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import IMAGES_DIR,TEST_DIR, TEST_FILTERED_CSV, TEST_CSV, RAW_CSV, FILTERED_CSV

images = {f.name for f in IMAGES_DIR.iterdir()}
# images = set(list(os.listdir(IMAGES_DIR)))
test_images = {f.name for f in TEST_DIR.iterdir()}

df = pd.read_csv(RAW_CSV)
total_rows = len(df)
df_filtered = df[df["Filename"].isin(images)]
df_filtered.to_csv(FILTERED_CSV, index = False)
filtered_rows = len(df_filtered)
print(filtered_rows)

