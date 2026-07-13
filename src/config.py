from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
RAW_DIR = DATA_DIR / "raw"
FILTER_DIR = DATA_DIR / "filter"
REPORTS_DIR = DATA_DIR / "reports"
TEST_DIR = DATA_DIR / "test"
RAW_CSV = RAW_DIR / "SewerML_Train.csv"
TEST_CSV = RAW_DIR / "SewerML_Test.csv"
FILTERED_CSV = FILTER_DIR / "SewerMl_Train_filter.csv"
TEST_FILTERED_CSV = FILTER_DIR / "SewerMl_Test_filter.csv"

for folder in [IMAGES_DIR, RAW_DIR, FILTER_DIR, REPORTS_DIR, TEST_DIR]:
    folder.mkdir(parents = True, exist_ok = True)


# import os

# # Folders
# PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# DATA_DIR = os.path.join(PROJECT_ROOT, "data")
# IMAGES_DIR = os.path.join(DATA_DIR, "images")
# RAW_DIR = os.path.join(DATA_DIR, "raw")
# FILTER_DIR = os.path.join(DATA_DIR, "filter")

# # Files
# RAW_CSV = os.path.join(RAW_DIR, "SewerML_Train.csv")
# FILTERED_CSV = os.path.join(FILTER_DIR, "SewerMl_Train_filter.csv")
# REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
# os.makedirs(IMAGES_DIR, exist_ok=True)
# os.makedirs(RAW_DIR, exist_ok=True)
# os.makedirs(FILTER_DIR, exist_ok=True)
# os.makedirs(REPORTS_DIR, exist_ok=True)

