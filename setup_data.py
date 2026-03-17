"""
setup_data.py
Copy raw data files from the Downloads folder into data/.
Run once before training.
"""

import os
import shutil

_DOWNLOADS = os.path.join(os.path.expanduser("~"), "Downloads")

SOURCES = {
    "train.csv": os.path.join(
        _DOWNLOADS, "Sample_arvyax_reflective_dataset.xlsx - Dataset_120.csv"
    ),
    "test.csv": os.path.join(
        _DOWNLOADS, "arvyax_test_inputs_120.xlsx - Sheet1.csv"
    ),
}


def setup():
    os.makedirs("data", exist_ok=True)
    all_ok = True
    for dest_name, src_path in SOURCES.items():
        dest = os.path.join("data", dest_name)
        if os.path.exists(dest):
            print(f"  [OK] data/{dest_name} already exists — skipping copy.")
            continue
        if os.path.exists(src_path):
            shutil.copy(src_path, dest)
            print(f"  [OK] Copied → data/{dest_name}")
        else:
            print(f"  [WARN] Source not found: {src_path}")
            print(f"         Please place your file at data/{dest_name} manually.")
            all_ok = False
    return all_ok


if __name__ == "__main__":
    ok = setup()
    if not ok:
        print("\nSome files are missing. Provide them manually before running train.py.")
    else:
        print("\nData ready. Run: python train.py")
