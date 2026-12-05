# Data folder

Datasets live here but are never committed to Git. Expected layout:

```
data/
  ddxplus/        release_train_patients.csv, release_validate_patients.csv,
                  release_test_patients.csv, release_evidences.json, release_conditions.json
  brfss/          LLCP2023.XPT (or another year)
  ptbxl/          PTB-XL files (ptbxl_database.csv, records100/, records500/)
  nih_cxr/        NIH ChestX-ray14 images and Data_Entry_2017.csv
  chexpert/       after registering at Stanford AIMI
  padchest/       after requesting access from BIMCV
  physionet/      credentialed datasets (MIMIC-IV, MIMIC-CXR-JPG, Symile-MIMIC, VinDr-CXR, BRAX)
```

Run `python scripts/download_open_data.py --help` for the open datasets.

Credentialed PhysioNet data must stay on machines you control. Do not upload it to GitHub, shared drives or online AI services.
