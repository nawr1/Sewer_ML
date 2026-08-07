# import sys
# import zipfile
# from pathlib import Path
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# from config import IMAGES_DIR

# zip_path = Path(r"C:\Users\lenovo\Downloads\train13.zip")
# with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#    zip_ref.extractall(IMAGES_DIR, members = None, pwd = None)
# zip_path.unlink()

import sys
import zipfile
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import IMAGES_DIR

downloads_dir = Path(r"C:\Users\lenovo\Downloads")
zip_files = sorted(downloads_dir.glob("train*.zip"))  

print(f"Found {len(zip_files)} files: {[f.name for f in zip_files]}")

for zip_path in zip_files:
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(IMAGES_DIR, members=None, pwd=None)
    zip_path.unlink()
    print(f"{zip_path.name} extracted and deleted.")