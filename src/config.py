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

# epoch 4-5 au dessus sur apprentissage pour resnet