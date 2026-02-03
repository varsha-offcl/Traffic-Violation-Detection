# Traffic Violation Detector (Streamlit)

This app runs three trained YOLO models to detect:
- No-helmet violations
- Triple riding
- License plates (for association only)

It supports image and video input, annotates outputs, associates each violation with a detected plate if visible, and logs all results to a CSV that you can view or export.

## Requirements

- Python 3.9–3.11 on Windows
- Internet access on first run if your models are YOLOv5 (torch.hub will fetch the yolov5 repo automatically)

## Install

From PowerShell in this folder:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

If you have a CUDA-capable GPU and drivers, consider installing the matching `torch` and `torchvision` CUDA wheels from https://pytorch.org/get-started/locally/ for better performance.

## Run

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

The UI opens in your browser. In the sidebar you can adjust the model paths; by default it points to:
- `helmet_improved_50epochs/weights/best.pt` (No-helmet model)
- `train4/weights/best.pt` (Triple-riding model)
- `train8/weights/best.pt` (License plate model)

Upload an image or a video and click to process. Annotated files and plate crops will be saved under `app/output/`.

## Notes

- All detections from the No-Helmet model are treated as helmet violations, and all detections from the Triple Riding model are treated as triple-riding violations. The License Plate model detections are used for association.
- OCR (reading the plate text) is not included to keep dependencies light, but can be added (e.g., PaddleOCR or EasyOCR) if you want text extraction too.
- For long videos, increase the frame stride to speed up processing.

## Exporting logs

Open the "View logs" tab to view or download the CSV (`app/output/logs.csv`).

## Troubleshooting

- If model loading fails with YOLOv8, the app will automatically try YOLOv5 via `torch.hub`. Ensure your internet connection is available on the first run.
- If you see `ImportError: No module named 'cv2'`, make sure `opencv-python` installed correctly and restart the app.
- If you have GPU but the app still runs on CPU, verify your CUDA torch build matches your driver and CUDA version.
