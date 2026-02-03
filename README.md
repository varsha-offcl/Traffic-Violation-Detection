# Traffic Violation Detector (Helmet / Triple Riding / Plate OCR)

Streamlit app that runs three YOLO models to detect traffic violations and license plates, then associates each violation with the nearest plate and performs OCR on the plate crop.

## What it does

- **Detects**
  - No-helmet violations (YOLO model)
  - Triple riding (YOLO model)
  - License plates (YOLO model)
- **Associates** each violation with a plate (spatial proximity)
- **Reads plate text (OCR)** using **EasyOCR** (primary) with **Tesseract** fallback
- **Exports logs** to `app/output/logs.csv` and saves annotated media + plate crops

## Quick start (Windows)

### 1) Create a virtual environment + install Python deps

From PowerShell in the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r app/requirements.txt

# OCR deps used by the app
pip install easyocr pytesseract
```

Notes:
- `app/requirements.txt` pins CUDA-enabled PyTorch wheels (`cu121`). If you don’t have CUDA, install CPU wheels from https://pytorch.org/get-started/locally/ instead.

### 2) Install Tesseract (optional but recommended)

- Install Tesseract OCR for Windows (UB Mannheim build is commonly used).
- The app currently expects it at:
  - `C:\Program Files\Tesseract-OCR\tesseract.exe`

If your path differs, update `TESSERACT_CMD` near the top of:
- [app/streamlit_app.py](app/streamlit_app.py)

### 3) Put your trained weights in the expected paths

By default the app looks for:
- Helmet model: `helmet_improved_50epochs/helmet_improved_50epochs/weights/best.pt`
- Triple riding model: `train4/train4/weights/best.pt`
- Plate model: `train8/train8/weights/best.pt`

These weight files are typically large and are ignored by git (see `.gitignore`).
If your files are elsewhere, you can also set the paths from the Streamlit sidebar.

### 4) Run the Streamlit app

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

## Outputs

Generated artifacts are written under:
- `app/output/media/` (annotated images/videos)
- `app/output/plates/` (plate crops)
- `app/output/logs.csv` (event log, downloadable in the UI)

These are ignored by git so your repo stays clean.

## Repo layout

- `app/streamlit_app.py` — main Streamlit UI + inference pipeline
- `app/app_utils.py` — shared helpers (YOLO wrapper, association, annotation, IO)
- `helmet_improved_50epochs/`, `train4/`, `train8/` — training runs (configs/results). Weights live under `*/weights/`.

## Troubleshooting

- **`easyocr` / `pytesseract` not found**: run `pip install easyocr pytesseract` in your venv.
- **Tesseract not found**: install Tesseract and/or update `TESSERACT_CMD` in the app.
- **Slow on CPU**: increase frame stride in the UI for videos, or install a CUDA-enabled torch build.

