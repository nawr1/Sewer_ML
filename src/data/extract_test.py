import sys
import zipfile
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import TEST_DIR

zip_path = Path(r"C:\Users\lenovo\Downloads\test01.zip")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
   zip_ref.extractall(TEST_DIR, members = None, pwd = None)
zip_path.unlink()