import sys
import argparse
import zipfile
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import IMAGES_DIR

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads_dir", type=str, required=True, help="Directory containing the train*.zip files")
    args = parser.parse_args()

    downloads_dir = Path(args.downloads_dir)
    zip_files = sorted(downloads_dir.glob("train*.zip"))

    print(f"Found {len(zip_files)} files: {[f.name for f in zip_files]}")

    for zip_path in zip_files:
        print(f"Extracting {zip_path.name}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(IMAGES_DIR, members=None, pwd=None)
        zip_path.unlink()
        print(f"{zip_path.name} extracted and deleted.")

if __name__ == "__main__":
    main()

# import sys
# import zipfile
# from pathlib import Path
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# from config import IMAGES_DIR

# downloads_dir = Path(r"C:\Users\lenovo\Downloads")
# zip_files = sorted(downloads_dir.glob("train*.zip"))  

# print(f"Found {len(zip_files)} files: {[f.name for f in zip_files]}")

# for zip_path in zip_files:
#     print(f"Extracting {zip_path.name}")
#     with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#         zip_ref.extractall(IMAGES_DIR, members=None, pwd=None)
#     zip_path.unlink()
#     print(f"{zip_path.name} extracted and deleted.")