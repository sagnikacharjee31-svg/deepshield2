<<<<<<< HEAD
# DeepShield - final project

## Run it
Double-click **run.bat** (first run creates `.venv`, installs packages and downloads the models - several GB, be patient).
It opens http://127.0.0.1:8000. The backend serves the one UI file `index.html`.
Optional: open `index.html` with VS Code Live Server (port 5500); it talks to the backend on port 8000.
`static/index.html` is only a redirect to `index.html`. Use 127.0.0.1 or localhost (other hostnames are rejected).

## How the files fit together
    run.bat                 starts the backend (FastAPI) and opens the app
    index.html              the whole UI (React via CDN): report, history, settings, teach/train
    backend/main.py        API: analyse, history, PDF/CSV, labels, train; uses the files below
    backend/detector.py    the 4 pretrained models, face crops, ensemble, video frame pipeline
    backend/verdict.py     scores -> REAL / INCONCLUSIVE / FAKE (images and videos); shared with the benchmark
    backend/calibrate.py   weights, Platt calibration, threshold selection, metrics
    backend/calibration.json  (created by benchmark --save or Train; delete to return to defaults)
    tools/benchmark.py     leakage-safe train/val/test benchmark   <- benchmark.bat
    tools/evaluate.py      older quick per-model check
    dataset/, dataset_videos/   put your labelled files here (see dataset/README.txt)
    reports/               benchmark reports are written here
    deepshield.db, saved_files/  your history and originals
    AUDIT.md               what was checked and found

## Detection, calibration and testing
See `AUDIT.md` for what was checked. DeepShield runs four pretrained models and shows each score on the report.
Until calibrated, the verdict is the mean of the two whole-image models with default 35% / 65% limits and the report
says so ("not validated").

**Measure it properly** (images in `dataset/real`, `dataset/ai_generated`, `dataset/manipulated`, `dataset/deepfake`):

    python -m tools.benchmark dataset                  # report only: confusion matrix, precision/recall/F1, FPR/FNR
    python -m tools.benchmark dataset --save           # also write backend/calibration.json (weights, Platt, limits)
    python -m tools.benchmark dataset --videos dataset_videos   # + videos (subfolders real/ and e.g. fake/)

Near-duplicate images are grouped and whole groups go to train/validation/test (60/20/20), weights are learned on train,
probability calibration and the Real/Fake limits on validation, and the test split is only reported. Use 100+ images per
split for numbers worth trusting. Delete `backend/calibration.json` to return to defaults.

Quick alternative: mark reports "It is real / It is fake" in the app, then Settings -> Train (unvalidated).
=======
# DEEPSHIELD
A TOOL TO DETECT WHETHER A PIC OR VIDEO IS DEEPFAKE OR NOT
>>>>>>> 4d4208902356d758f316a57935161f008811f498
