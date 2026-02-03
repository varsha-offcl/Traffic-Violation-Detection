import os
import sys
import csv
import time
import tempfile
import uuid
import io
import zipfile
import logging
import warnings
from typing import List, Tuple, Optional, Dict
import glob

# OCR libraries
import easyocr
import pytesseract

# Streamlit & UI extras
import streamlit as st
from streamlit_extras.switch_page_button import switch_page
from streamlit_extras.metric_cards import style_metric_cards
from streamlit_option_menu import option_menu

# YOLO
from ultralytics import YOLO

# app_utils
try:
    from app_utils import (
        UniversalYOLO,
        Detection,
        annotate,
        associate_violations_with_plates,
        crop_region,
        save_image,
        ensure_dir,
        decode_image_bytes,
        image_to_bytes,
        now_ts,
        smart_associate as imported_smart_associate,
    )
    smart_associate = imported_smart_associate

except Exception:
    from app_utils import (
        UniversalYOLO,
        Detection,
        annotate,
        associate_violations_with_plates,
        crop_region,
        save_image,
        ensure_dir,
        decode_image_bytes,
        image_to_bytes,
        now_ts,
    )

    def smart_associate(violations, plates):
        results = []
        for v in violations:
            best_plate = None
            best_dist = float("inf")

            try:
                vx1, vy1, vx2, vy2 = v.bbox
            except:
                bbox = getattr(v, "bbox", None)
                if bbox:
                    vx1, vy1, vx2, vy2 = bbox
                else:
                    results.append((v, None))
                    continue

            v_center = ((vx1 + vx2)/2, (vy1 + vy2)/2)

            for p in plates:
                try:
                    px1, py1, px2, py2 = p.bbox
                except:
                    bbox = getattr(p, "bbox", None)
                    if bbox:
                        px1, py1, px2, py2 = bbox
                    else:
                        continue

                p_center = ((px1 + px2)/2, (py1 + py2)/2)

                dist = ((v_center[0]-p_center[0])**2 + (v_center[1]-p_center[1])**2)**0.5
                if dist < best_dist:
                    best_plate = p
                    best_dist = dist

            results.append((v, best_plate))
        return results

# other imports
import numpy as np
import cv2
import pandas as pd

import torch


# TESSERACT & EASY OCR
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# EasyOCR reader
# Note: Tesseract is CPU-only; only EasyOCR can optionally use CUDA.
USE_EASYOCR_GPU = torch.cuda.is_available()
try:
    ocr_reader = easyocr.Reader(['en'], gpu=USE_EASYOCR_GPU)
except:
    ocr_reader = easyocr.Reader(['en'], gpu=False)

# STREAMLIT CONFIG
st.set_page_config(
    page_title="Traffic Violation Detector",
    page_icon="🚦",
    layout="wide"
)

warnings.filterwarnings("ignore", message=".*torch.*")
logging.getLogger("torch").setLevel(logging.ERROR)

# PATHS

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

DEFAULT_PATHS = {
    'helmet': os.path.join(BASE_DIR, 'helmet_improved_50epochs', 'helmet_improved_50epochs', 'weights', 'best.pt'),
    'triple': os.path.join(BASE_DIR, 'train4', 'train4', 'weights', 'best.pt'),
    # 🌍 License Plate Detector - Using trained model
    'plate': os.path.join(BASE_DIR, 'train8', 'train8', 'weights', 'best.pt')
}


OUTPUT_DIR = os.path.join(BASE_DIR, "app", "output")
MEDIA_DIR = os.path.join(OUTPUT_DIR, "media")
PLATES_DIR = os.path.join(OUTPUT_DIR, "plates")
LOG_CSV = os.path.join(OUTPUT_DIR, "logs.csv")

ensure_dir(OUTPUT_DIR)
ensure_dir(MEDIA_DIR)
ensure_dir(PLATES_DIR)

LOG_FIELDS = [
    'timestamp','input_type','source','frame_index',
    'violation_type','cls_name','confidence',
    'plate_associated','plate_crop_path','plate_text',
    'annotated_media_path'
]

LEGACY_LOG_FIELDS_V1 = [
    'timestamp','input_type','source','frame_index',
    'violation_type','cls_name','confidence',
    'plate_associated','plate_crop_path',
    'annotated_media_path'
]

# LOAD MODELS
@st.cache_resource(show_spinner=False)
def load_models(helmet_path, triple_path, plate_path):

    helmet = UniversalYOLO(helmet_path, "helmet")
    triple = UniversalYOLO(triple_path, "triple")

    # License plate model (no silent fallback; fallback must be explicit in UI)
    if not plate_path:
        raise RuntimeError("Plate model path is empty. Provide a valid .pt path (e.g., train8/train8/weights/best.pt).")

    try:
        plate = YOLO(plate_path)
        _ = plate.names
    except Exception as e:
        raise RuntimeError(
            f"Failed to load plate model '{plate_path}'. "
            f"Check the path/weights and try again. Root cause: {e}"
        )

    return helmet, triple, plate

# LOGGING
def ensure_log_csv_schema():
    """Ensure logs.csv has the current schema (adds plate_text column).

    Older versions created logs.csv without 'plate_text'. If we append new rows
    with the updated schema to an old header, the CSV becomes column-misaligned.
    This upgrader rewrites the file with the latest header and preserves data.
    """
    if not os.path.exists(LOG_CSV):
        return

    try:
        with open(LOG_CSV, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
    except Exception:
        return

    if not header:
        return

    header = [h.strip() for h in header]
    if header == LOG_FIELDS:
        return

    # Only auto-upgrade the known legacy schema.
    if header != LEGACY_LOG_FIELDS_V1:
        return

    tmp_path = LOG_CSV + ".tmp"
    try:
        with open(LOG_CSV, "r", newline="", encoding="utf-8") as src, open(tmp_path, "w", newline="", encoding="utf-8") as dst:
            r = csv.reader(src)
            _ = next(r, None)  # consume legacy header

            w = csv.DictWriter(dst, fieldnames=LOG_FIELDS)
            w.writeheader()

            for row in r:
                if not row:
                    continue

                # If a row already has the new field count, assume it was written
                # by the newer code (even though the header was legacy).
                if len(row) == len(LOG_FIELDS):
                    mapped = {LOG_FIELDS[i]: row[i] for i in range(len(LOG_FIELDS))}
                # If it has legacy count, map to legacy header and leave plate_text blank.
                elif len(row) == len(LEGACY_LOG_FIELDS_V1):
                    mapped = {LEGACY_LOG_FIELDS_V1[i]: row[i] for i in range(len(LEGACY_LOG_FIELDS_V1))}
                    mapped['plate_text'] = ''
                # If it has legacy+1, it's typically: ... plate_crop_path, plate_text, annotated_media_path
                elif len(row) == len(LEGACY_LOG_FIELDS_V1) + 1:
                    mapped = {}
                    for i, key in enumerate(LOG_FIELDS):
                        mapped[key] = row[i] if i < len(row) else ''
                else:
                    mapped = {LEGACY_LOG_FIELDS_V1[i]: row[i] for i in range(min(len(row), len(LEGACY_LOG_FIELDS_V1)))}
                    mapped.setdefault('plate_text', '')

                for k in LOG_FIELDS:
                    mapped.setdefault(k, '')
                w.writerow(mapped)

        os.replace(tmp_path, LOG_CSV)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass

def write_logs(rows):
    ensure_log_csv_schema()
    file_exists = os.path.exists(LOG_CSV)
    try:
        with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=LOG_FIELDS
            )
            if not file_exists:
                writer.writeheader()
            for r in rows:
                for field in writer.fieldnames:
                    if field not in r:
                        r[field] = ""
                writer.writerow(r)

    except PermissionError:
        st.error("Close logs.csv and try again.")

# HELPER: RESOLVE WEIGHTS
def resolve_weights_path(user_path, folder_name):
    """
    Resolve weights path for helmet & triple models.
    Searches common locations if direct path doesn't exist.
    """

    candidates = []

    if user_path:
        candidates.append(user_path)

    candidates.append(os.path.join(BASE_DIR, folder_name, 'weights', 'best.pt'))
    candidates.append(os.path.join(BASE_DIR, folder_name, folder_name, 'weights', 'best.pt'))

    for pattern in [
        os.path.join(BASE_DIR, folder_name, '**', 'best.pt'),
        os.path.join(BASE_DIR, folder_name, '**', 'last.pt')
    ]:
        for p in glob.glob(pattern, recursive=True):
            candidates.append(p)

    for p in candidates:
        if p and os.path.exists(p):
            return p

    return None

def resolve_plate_path(user_path):
    """
    Resolve weights path for plate model.
    Searches common locations if direct path doesn't exist.
    """
    candidates = []

    if user_path:
        candidates.append(user_path)

    # Try default train8 location
    candidates.append(os.path.join(BASE_DIR, 'train8', 'train8', 'weights', 'best.pt'))
    candidates.append(os.path.join(BASE_DIR, 'train8', 'weights', 'best.pt'))
    
    # Search for any plate-related models
    for pattern in [
        os.path.join(BASE_DIR, 'train8', '**', 'best.pt'),
        os.path.join(BASE_DIR, 'train8', '**', 'last.pt'),
        os.path.join(BASE_DIR, '**', '*plate*.pt'),
        os.path.join(BASE_DIR, '**', 'plate*.pt')
    ]:
        for p in glob.glob(pattern, recursive=True):
            candidates.append(p)

    # Standard YOLOv8 models (as fallback)
    standard_models = ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt']
    if user_path in standard_models:
        return user_path

    for p in candidates:
        if p and os.path.exists(p):
            return p

    # No silent fallback: returning None forces the UI to show an error.
    return None

# EXPAND BBOX (ENSURE FULL PLATE CAPTURE)
def expand_bbox(bbox, img_shape, padding_ratio=0.2):
    """
    Expand bounding box to ensure full two-line plate is captured.
    """
    x1, y1, x2, y2 = bbox
    h, w = img_shape[:2]
    
    box_w = x2 - x1
    box_h = y2 - y1
    
    # Add padding - more vertical padding for two-line plates
    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio * 2.5)  # More vertical padding for two lines
    
    x1_new = max(0, int(x1 - pad_x))
    y1_new = max(0, int(y1 - pad_y))
    x2_new = min(w, int(x2 + pad_x))
    y2_new = min(h, int(y2 + pad_y))
    
    return (x1_new, y1_new, x2_new, y2_new)

# TIGHTEN CROP (IMPROVE OCR)
def tighten_crop(crop):
    """
    Strong inner crop to remove IND strip, bolts, borders.
    This is CRITICAL for OCR stability.
    """
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return crop

    # Avoid trimming left/right edges: state-code letters often sit near borders.
    left = int(w * 0.00)
    right = int(w * 1.00)
    top = int(h * 0.05)
    bottom = int(h * 0.97)

    if right <= left or bottom <= top:
        return crop

    return crop[top:bottom, left:right]

def detect_plates_bottom_half(img, plate_model, conf, iou, imgsz: int = 960, y_start_ratio: float = 0.35):
    h, w = img.shape[:2]
    y_start = int(h * y_start_ratio)

    crop = img[y_start:h, :]

    # Force Ultralytics to use GPU if available; otherwise CPU.
    device = 0 if torch.cuda.is_available() else "cpu"
    results = plate_model(crop, conf=conf, iou=iou, imgsz=imgsz, device=device)

    detections = []

    if len(results):
        boxes = getattr(results[0], "boxes", None)
        if boxes is not None:
            for b in boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
                c = float(b.conf[0])

                if c < conf:
                    continue

                # Clamp to crop bounds
                crop_h, crop_w = crop.shape[:2]
                x1 = max(0, min(crop_w, x1))
                x2 = max(0, min(crop_w, x2))
                y1 = max(0, min(crop_h, y1))
                y2 = max(0, min(crop_h, y2))

                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append(
                    Detection(
                        bbox=(x1, y1 + y_start, x2, y2 + y_start),
                        conf=c,
                        cls_name="plate",
                        model="plate"
                    )
                )

    return detections


def detect_plates_full_frame(img, plate_model, conf, iou, imgsz: int = 960):
    device = 0 if torch.cuda.is_available() else "cpu"
    results = plate_model(img, conf=conf, iou=iou, imgsz=imgsz, device=device)
    detections: List[Detection] = []

    if len(results):
        boxes = getattr(results[0], "boxes", None)
        if boxes is not None:
            h, w = img.shape[:2]
            for b in boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
                c = float(b.conf[0])
                if c < conf:
                    continue

                x1 = max(0, min(w, x1))
                x2 = max(0, min(w, x2))
                y1 = max(0, min(h, y1))
                y2 = max(0, min(h, y2))
                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        conf=c,
                        cls_name="plate",
                        model="plate",
                    )
                )

    return detections


def detect_plates_adaptive(img, plate_model, conf, iou) -> List[Detection]:
    """More tolerant plate detection for photos.

    Some images fail because plates are not in the bottom crop, are small, or
    confidence is slightly below the chosen threshold. This tries a small set
    of fallback passes.
    """
    raw: List[Detection] = []

    raw.extend(detect_plates_bottom_half(img, plate_model, conf=conf, iou=iou, imgsz=960, y_start_ratio=0.35))

    if not raw:
        raw.extend(detect_plates_full_frame(img, plate_model, conf=conf, iou=iou, imgsz=960))

    if not raw:
        conf2 = max(0.15, float(conf) * 0.7)
        raw.extend(detect_plates_bottom_half(img, plate_model, conf=conf2, iou=iou, imgsz=960, y_start_ratio=0.20))

    if not raw:
        conf2 = max(0.15, float(conf) * 0.7)
        raw.extend(detect_plates_full_frame(img, plate_model, conf=conf2, iou=iou, imgsz=1280))

    return raw


def select_plate_detections(plate_dets: List[Detection], img_shape) -> List[Detection]:
    """Return one plausible plate bbox per vehicle.

    Heuristics:
    - Filter out boxes that are too large/small or have implausible aspect ratio.
    - Cluster by spatial proximity so multiple vehicles keep separate plates.
    """

    img_h, img_w = img_shape[:2]
    img_area = float(img_h * img_w)

    def _box_metrics(d: Detection):
        x1, y1, x2, y2 = d.bbox
        bw = max(0.0, float(x2 - x1))
        bh = max(0.0, float(y2 - y1))
        area = bw * bh
        ar = bw / (bh + 1e-6)
        cx = float(x1 + x2) / 2.0
        cy = float(y1 + y2) / 2.0
        return bw, bh, area, ar, cx, cy

    def _is_plausible_plate(d: Detection) -> bool:
        bw, bh, area, ar, _, _ = _box_metrics(d)
        if bw < 10 or bh < 10:
            return False
        # Plates are small relative to a full frame
        if area < 600:
            return False
        if area > 0.08 * img_area:
            return False
        # Typical plate aspect ratio is wide
        if ar < 1.3 or ar > 6.5:
            return False
        # Reasonable size relative to image
        if bh < 0.012 * img_h or bh > 0.25 * img_h:
            return False
        if bw < 0.04 * img_w or bw > 0.75 * img_w:
            return False
        return True

    candidates = [d for d in plate_dets if _is_plausible_plate(d)]

    # Fallback: if filtering removed everything, keep only the best small-ish box.
    if not candidates and plate_dets:
        def rank(d: Detection):
            _, _, area, _, _, _ = _box_metrics(d)
            return (float(d.conf), -area)
        # Avoid extreme full-frame boxes
        non_huge = [d for d in plate_dets if _box_metrics(d)[2] <= 0.30 * img_area]
        pool = non_huge or plate_dets
        return [max(pool, key=rank)]

    if not candidates:
        return []

    # Cluster by center distance to keep one per vehicle.
    cluster_thresh = max(80.0, 0.20 * min(float(img_w), float(img_h)))
    clusters: List[List[Detection]] = []

    def rank(d: Detection):
        _, _, area, _, _, _ = _box_metrics(d)
        return (float(d.conf), -area)

    for d in sorted(candidates, key=rank, reverse=True):
        _, _, _, _, cx, cy = _box_metrics(d)
        placed = False
        for c in clusters:
            _, _, _, _, ccx, ccy = _box_metrics(c[0])
            if ((cx - ccx) ** 2 + (cy - ccy) ** 2) ** 0.5 <= cluster_thresh:
                c.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])

    selected: List[Detection] = []
    for c in clusters:
        selected.append(max(c, key=rank))
    return selected
def run_hybrid_ocr(crop):

    diagnostics = {}
    final = ""

    if crop is None or crop.size == 0:
        return "", {"final": ""}

    # ---------------- PREPROCESS (MULTI-VARIANT) ----------------
    try:
        if len(crop.shape) == 3:
            gray0 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray0 = crop.copy()

        # Normalize scale for OCR (bigger helps both EasyOCR and Tesseract)
        gray0 = cv2.resize(gray0, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        # Contrast normalize
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_clahe = clahe.apply(gray0)

        # Denoise a bit
        gray_dn = cv2.bilateralFilter(gray_clahe, 9, 75, 75)

        # Binary variants
        _, th_otsu = cv2.threshold(gray_dn, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th_adapt = cv2.adaptiveThreshold(
            gray_dn, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
        )

        variants_gray = [gray_dn, th_otsu, th_adapt]
        variants_bgr = [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in variants_gray]
        diagnostics["variants"] = ["gray_dn", "th_otsu", "th_adapt"]

    except Exception as e:
        diagnostics["preprocess_error"] = str(e)
        variants_gray = [crop.copy() if len(crop.shape) == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)]
        variants_bgr = [crop.copy()]

    # ---------------- EASYOCR (TRY MULTIPLE VARIANTS) ----------------
    easy_text = ""
    easy_candidates = []
    try:
        allowlist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        for name, img_bgr in zip(diagnostics.get("variants", []), variants_bgr):
            results = ocr_reader.readtext(
                img_bgr,
                paragraph=False,
                allowlist=allowlist,
                decoder="beamsearch",
                detail=1,
            )
            if results:
                lines = []
                avg_conf = 0.0
                for r in results:
                    if len(r) >= 2 and r[1]:
                        bbox = r[0]
                        text = r[1].strip()
                        conf = float(r[2]) if len(r) > 2 else 0.5
                        avg_conf += conf
                        if bbox:
                            y_vals = [p[1] for p in bbox]
                            avg_y = sum(y_vals) / len(y_vals)
                            lines.append((avg_y, text))

                if lines:
                    lines.sort(key=lambda x: x[0])
                    merged = "".join([t for _, t in lines])
                    avg_conf = avg_conf / max(len(results), 1)
                    easy_candidates.append((name, merged, avg_conf))

        diagnostics["easy_candidates"] = easy_candidates
        if easy_candidates:
            # Pick highest confidence candidate
            easy_candidates.sort(key=lambda x: (x[2], len(x[1])), reverse=True)
            easy_text = easy_candidates[0][1]
    except Exception as e:
        diagnostics["easy_error"] = str(e)

    # ---------------- TESSERACT (TRY MULTIPLE VARIANTS) ----------------
    t_text = ""
    tess_candidates = []
    try:
        whitelist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        configs = [
            f"--oem 3 --psm 6 -c tessedit_char_whitelist={whitelist}",
            f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}",
            f"--oem 3 --psm 8 -c tessedit_char_whitelist={whitelist}",
            # sparse text / single line fallbacks (often better for plates)
            f"--oem 3 --psm 11 -c tessedit_char_whitelist={whitelist}",
            f"--oem 3 --psm 13 -c tessedit_char_whitelist={whitelist}",
        ]
        for name, img_gray in zip(diagnostics.get("variants", []), variants_gray):
            for cfg in configs:
                txt = pytesseract.image_to_string(img_gray, config=cfg).strip()
                if txt:
                    tess_candidates.append((name, cfg, txt))

        diagnostics["tess_candidates"] = tess_candidates
        if tess_candidates:
            # Prefer longer raw strings; we'll pattern-filter later.
            tess_candidates.sort(key=lambda x: len(x[2]), reverse=True)
            t_text = tess_candidates[0][2]
    except Exception as e:
        diagnostics["tesseract_error"] = str(e)

    # ---------------- HELPERS ----------------
    import re

    def clean(t: str) -> str:
        if not t:
            return ""
        return re.sub(r"[^A-Z0-9]", "", t.upper())

    def coerce_plate(text: str) -> str:
        """Coerce OCR text into a plausible Indian plate string.

        Corrects ambiguous characters only when they appear in an unexpected slot
        (e.g., 'Z' in a digit slot -> '2', '8' in a letter slot -> 'B').
        Returns "" if no template can be satisfied.
        """

        s = clean(text)
        if not s:
            return ""

        digit_from_letter = {
            "O": "0",
            "Q": "0",
            "D": "0",
            "I": "1",
            "L": "1",
            "Z": "2",
            "S": "5",
            "B": "8",
            "G": "6",
            "T": "7",
        }
        letter_from_digit = {
            "0": "O",
            "1": "I",
            "2": "Z",
            "5": "S",
            "8": "B",
            "6": "G",
            "7": "T",
        }

        def is_digit(ch: str) -> bool:
            return "0" <= ch <= "9"

        def is_letter(ch: str) -> bool:
            return "A" <= ch <= "Z"

        def try_template(s: str, template: str) -> tuple[str, int] | tuple[str, None]:
            # template uses: L (letter), D (digit), or fixed letters like 'B'/'H'
            if len(s) != len(template):
                return "", None
            out = []
            conversions = 0
            for ch, t in zip(s, template):
                if t == "L":
                    if is_letter(ch):
                        out.append(ch)
                    elif ch in letter_from_digit:
                        out.append(letter_from_digit[ch])
                        conversions += 1
                    else:
                        return "", None
                elif t == "D":
                    if is_digit(ch):
                        out.append(ch)
                    elif ch in digit_from_letter:
                        out.append(digit_from_letter[ch])
                        conversions += 1
                    else:
                        return "", None
                else:
                    # fixed literal (e.g., 'B', 'H')
                    if ch == t:
                        out.append(ch)
                    else:
                        # allow digit->letter coercion to fixed char, e.g. '8' -> 'B'
                        coerced = letter_from_digit.get(ch)
                        if coerced == t:
                            out.append(t)
                            conversions += 1
                        else:
                            return "", None
            return "".join(out), conversions

        # Common Indian formats
        # - Standard: LLDD(L|LL|LLL)DDDD
        # - Bharat (BH): DDBHDDDDLL
        templates = [
            "LLDD L DDDD".replace(" ", ""),
            "LLDD LL DDDD".replace(" ", ""),
            "LLDD LLL DDDD".replace(" ", ""),
            "DDBHDDDDLL",
        ]

        best = ""
        best_conv: int | None = None
        for tmpl in templates:
            cand, conv = try_template(s, tmpl)
            if conv is None or not cand:
                continue
            if best_conv is None or conv < best_conv:
                best = cand
                best_conv = conv
        return best

    def normalize_plate(text: str) -> str:
        return coerce_plate(text)

    
    # ---------------- CLEAN ----------------
    easy_clean = normalize_plate(easy_text)
    tess_clean = normalize_plate(t_text)

    diagnostics["easy_clean"] = easy_clean
    diagnostics["tess_clean"] = tess_clean

    # ---------------- FINAL OCR SELECTION ----------------
    # Prefer plausible plate-format strings; avoid overly-long garbage outputs.
    import re

    def is_plausible_plate_text(s: str) -> bool:
        if not s:
            return False
        patterns = [
            r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$",  # KA03AB1234, MH12DE1433
            r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$",          # 21BH2345AA
        ]
        return any(re.fullmatch(p, s) for p in patterns)

    final = ""
    candidates = [c for c in [easy_clean, tess_clean] if c]
    if candidates:
        valid = [c for c in candidates if is_plausible_plate_text(c)]
        if valid:
            # Prefer EasyOCR if it produced a valid string with confidence.
            easy_conf = 0.0
            try:
                if easy_candidates:
                    # Conf for the candidate we picked into easy_text.
                    easy_conf = float(easy_candidates[0][2])
            except Exception:
                easy_conf = 0.0

            def score(s: str):
                length_penalty = abs(len(s) - 10)
                # Prefer output from EasyOCR when it matches.
                from_easy = 1 if s == easy_clean and easy_conf > 0 else 0
                return (from_easy, -length_penalty)

            final = max(valid, key=score)
        else:
            # No valid-looking plate => return empty instead of a wrong guess.
            final = ""

    diagnostics["final"] = final
    return final, diagnostics


# ------------------------------------------------
# SIDEBAR UI
# ------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/traffic-light.png", width=64)
    st.header("Settings")

    selected = option_menu(
        "Navigation",
        ["Run", "Logs", "Settings", "About"],
        icons=["play", "clock-history", "gear", "info-circle"],
        menu_icon="cast",
        default_index=0
    )

    st.subheader("Models")

    helmet_path = st.text_input("Helmet model", DEFAULT_PATHS["helmet"])
    triple_path = st.text_input("Triple model", DEFAULT_PATHS["triple"])

    # ⭐ License Plate Model
    plate_path = st.text_input(
        "License Plate model",
        DEFAULT_PATHS["plate"],
        help="Path to your trained license plate detection model. Default: train8/train8/weights/best.pt"
    )

    st.subheader("Thresholds")
    conf_thr_helmet = st.slider("Helmet confidence", 0.1, 0.9, 0.35)
    conf_thr_triple = st.slider("Triple confidence", 0.1, 0.9, 0.35)
    conf_thr_plate = st.slider("Plate confidence", 0.1, 0.9, 0.25)
    iou_thr = st.slider("NMS IoU", 0.1, 0.9, 0.45)
    frame_stride = st.slider("Video frame stride", 1, 10, 3)

# init session
if "last_rows" not in st.session_state:
    st.session_state.last_rows = []

if "last_annotated_path" not in st.session_state:
    st.session_state.last_annotated_path = ""

if selected == "Run":
    st.title("🚦 Traffic Violation Detector (Universal Plates)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Helmet violations (last run)", 0)
    c2.metric("Triple violations (last run)", 0)
    c3.metric("Associated plates (last run)", 0)
    style_metric_cards(background_color="#111827", border_color="#1f2937", border_left_color="#3B82F6")

    mode = st.radio("Input mode", ["Image", "Video", "Camera"], horizontal=True)
    if mode == "Image":
        uploaded = st.file_uploader("Upload image(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    elif mode == "Video":
        uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"], accept_multiple_files=False)
    else:
        uploaded = None
        cam = st.camera_input("Take a photo")

    if (uploaded is not None and (isinstance(uploaded, list) and len(uploaded) > 0 or not isinstance(uploaded, list))) or (mode == "Camera" and cam is not None):
        # Load models
        with st.spinner("Loading models..."):
            try:
                resolved_helmet = resolve_weights_path(helmet_path, 'helmet_improved_50epochs')
                resolved_triple = resolve_weights_path(triple_path, 'train4')
                
                # Resolve plate model path
                resolved_plate = resolve_plate_path(plate_path)

                if not resolved_helmet:
                    st.error("Helmet model not found. Correct the path in the sidebar.")
                    st.stop()
                if not resolved_triple:
                    st.error("Triple model not found. Correct the path in the sidebar.")
                    st.stop()

                if not resolved_plate:
                    st.error(
                        "License plate model not found. Set the correct path in the sidebar "
                        "(e.g., train8/train8/weights/best.pt)."
                    )
                    st.stop()

                helmet_model, triple_model, plate_model = load_models(resolved_helmet, resolved_triple, resolved_plate)
                
                # No silent fallback: if we got here, plate weights were resolved.
            except Exception as e:
                st.error(f"Failed to load models: {e}")
                st.stop()

        # ---------- IMAGE MODE ----------
        if mode == "Image":
            rows_all = []
            gallery_cols = st.columns(3)
            for idx, up in enumerate(uploaded):
                img_bgr = decode_image_bytes(up.read())
                if img_bgr is None:
                    st.warning(f"Could not read image {up.name}")
                    continue

                with st.spinner(f"Detecting in {up.name}..."):
                    # ---------------- HELMET & TRIPLE ----------------
                    helmet_det = helmet_model.predict(
                        img_bgr,
                        conf=conf_thr_helmet,
                        iou=iou_thr
                    )

                    triple_det = triple_model.predict(
                        img_bgr,
                        conf=conf_thr_triple,
                        iou=iou_thr
                    )

                    # ---------------- PLATE (ADAPTIVE) ----------------
                    plate_det_raw = detect_plates_adaptive(
                        img_bgr,
                        plate_model,
                        conf=conf_thr_plate,
                        iou=iou_thr,
                    )
                    plate_det = select_plate_detections(plate_det_raw, img_bgr.shape)
                    # ---------------- VIOLATIONS + ANNOTATION ----------------
                    violations: List[Detection] = []
                    violations.extend(helmet_det)
                    violations.extend(triple_det)

                    assoc = smart_associate(violations, plate_det)
                    annotated = annotate(img_bgr, helmet_det + triple_det + plate_det)

                    # debug
                    print("PLATE DETECTIONS raw/selected:", len(plate_det_raw), len(plate_det))
                    print("HELMET DETECTIONS (count):", len(helmet_det))
                    print("TRIPLE DETECTIONS (count):", len(triple_det))

                ts_id = str(int(time.time()))
                out_img_path = os.path.join(MEDIA_DIR, f"annotated_{ts_id}_{idx}.jpg")
                save_image(annotated, out_img_path)

                rows = []
                # OCR each selected plate once (one plate per vehicle)
                plate_info: Dict[int, Dict[str, str]] = {}
                for p in plate_det:
                    expanded_bbox = expand_bbox(p.bbox, img_bgr.shape)
                    raw_crop = crop_region(img_bgr, expanded_bbox, tighten=False)
                    tight = tighten_crop(raw_crop)

                    crop_name = f"plate_{ts_id}_{uuid.uuid4().hex[:6]}.jpg"
                    plate_crop_path = os.path.join(PLATES_DIR, crop_name)
                    save_image(tight, plate_crop_path)

                    ocr_text, diag = run_hybrid_ocr(tight)
                    print("OCR DIAG:", diag.get("easy_candidates", None), diag.get("tess_candidates", None), diag.get("final", None))

                    plate_info[id(p)] = {
                        "plate_crop_path": plate_crop_path,
                        "plate_text": ocr_text,
                    }

                used_plate_ids = {id(p) for (_, p) in assoc if p is not None}
                
                # First, process plates associated with violations
                for (v, p) in assoc:
                    plate_crop_path = ''
                    ocr_text = ''
                    if p is not None:
                        info = plate_info.get(id(p), {})
                        plate_crop_path = info.get("plate_crop_path", "")
                        ocr_text = info.get("plate_text", "")

                    rows.append({
                        'timestamp': now_ts(),
                        'input_type': 'image',
                        'source': up.name,
                        'frame_index': -1,
                        'violation_type': v.model,
                        'cls_name': v.cls_name,
                        'confidence': round(v.conf, 3),
                        'plate_associated': bool(p is not None),
                        'plate_crop_path': plate_crop_path,
                        'plate_text': ocr_text,
                        'annotated_media_path': out_img_path,
                    })
                
                # Log remaining selected plates once per vehicle
                for p in plate_det:
                    if id(p) in used_plate_ids:
                        continue
                    info = plate_info.get(id(p), {})
                    rows.append({
                        'timestamp': now_ts(),
                        'input_type': 'image',
                        'source': up.name,
                        'frame_index': -1,
                        'violation_type': 'none',
                        'cls_name': 'plate_only',
                        'confidence': round(p.conf, 3),
                        'plate_associated': False,
                        'plate_crop_path': info.get('plate_crop_path', ''),
                        'plate_text': info.get('plate_text', ''),
                        'annotated_media_path': out_img_path,
                    })

                write_logs(rows)
                rows_all.extend(rows)

                # display
                with gallery_cols[idx % 3]:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"{up.name}", use_column_width=True)

                    img_plate_texts = [r['plate_text'] for r in rows if r['plate_text']]
                    if len(img_plate_texts):
                        unique_plates = sorted(set(img_plate_texts))
                        plate_html = ", ".join(unique_plates)
                        st.markdown(
                            f"""
                            <div style="
                                background-color:#111827;
                                padding:10px;
                                border-radius:10px;
                                text-align:center;
                                border:1px solid #1f2937;
                                margin-top:10px;">
                                <span style="color:#3B82F6;font-size:14px;font-weight:600;">
                                    Detected Plate(s):
                                </span>
                                <span style="color:white;font-size:16px;font-weight:700;">
                                    {plate_html}
                                </span>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    st.download_button("Download annotated", data=image_to_bytes(annotated, 'JPEG'), file_name=os.path.basename(out_img_path), mime='image/jpeg')

            helmet_count = sum(1 for r in rows_all if r['violation_type'] == 'helmet')
            triple_count = sum(1 for r in rows_all if r['violation_type'] == 'triple')
            plate_assoc = sum(1 for r in rows_all if r['plate_associated'])
            c1.metric("Helmet violations (last run)", helmet_count)
            c2.metric("Triple violations (last run)", triple_count)
            c3.metric("Associated plates (last run)", plate_assoc)
            st.session_state.last_rows = rows_all

            st.success(f"Processed {len(rows_all)} violation(s) across {len(uploaded)} image(s).")

        # ---------- VIDEO MODE ----------
        elif mode == "Video" and uploaded is not None:
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=os.path.splitext(uploaded.name)[1])
            with os.fdopen(tmp_fd, 'wb') as f:
                f.write(uploaded.read())

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                st.error("Could not open video")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            ts_id = str(int(time.time()))
            out_vid_path = os.path.join(MEDIA_DIR, f"annotated_{ts_id}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(out_vid_path, fourcc, fps / frame_stride, (W, H))

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            rows = []
            frame_idx = -1
            prog = st.progress(0.0, text="Processing video...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                if frame_idx % frame_stride != 0:
                    continue

                helmet_det = helmet_model.predict(frame, conf=conf_thr_helmet, iou=iou_thr)
                triple_det = triple_model.predict(frame, conf=conf_thr_triple, iou=iou_thr)

                plate_det_raw = detect_plates_full_frame(frame, plate_model, conf=conf_thr_plate, iou=iou_thr, imgsz=960)
                plate_det = select_plate_detections(plate_det_raw, frame.shape)

                violations: List[Detection] = []
                violations += helmet_det
                violations += triple_det
                assoc = smart_associate(violations, plate_det)
                annotated = annotate(frame, helmet_det + triple_det + plate_det)

                for (v, p) in assoc:
                    plate_crop_path = ''
                    plate_text = ''
                    if p is not None:
                        # Expand bbox to capture full two-line plate
                        expanded_bbox = expand_bbox(p.bbox, frame.shape)
                        raw_crop = crop_region(frame, expanded_bbox, tighten=False)
                        tight = tighten_crop(raw_crop)

                        crop_name = f"plate_{ts_id}_{frame_idx}_{uuid.uuid4().hex[:6]}.jpg"
                        plate_crop_path = os.path.join(PLATES_DIR, crop_name)
                        save_image(tight, plate_crop_path)

                        plate_text, diag = run_hybrid_ocr(tight)
                        print("VID OCR DIAG:", diag.get("final", None))

                    rows.append({
                        'timestamp': now_ts(),
                        'input_type': 'video',
                        'source': uploaded.name,
                        'frame_index': frame_idx,
                        'violation_type': v.model,
                        'cls_name': v.cls_name,
                        'confidence': round(v.conf, 3),
                        'plate_associated': bool(p is not None),
                        'plate_crop_path': plate_crop_path,
                        'plate_text': plate_text,
                        'annotated_media_path': out_vid_path,
                    })

                writer.write(annotated)
                if total_frames:
                    prog.progress(min(1.0, frame_idx / total_frames))

            cap.release()
            writer.release()

            write_logs(rows)

            st.video(out_vid_path)
            st.download_button("Download annotated video", data=open(out_vid_path, 'rb').read(), file_name=os.path.basename(out_vid_path), mime='video/mp4')
            st.success(f"Processed video. Logged {len(rows)} violation(s). Saved annotated video to {out_vid_path}")
            st.session_state.last_rows = rows
            st.session_state.last_annotated_path = out_vid_path

        # ---------- CAMERA MODE ----------
        else:
            if mode == "Camera" and cam is not None:
                img_bgr = decode_image_bytes(cam.getvalue())
                if img_bgr is not None:
                    with st.spinner("Detecting in captured photo..."):
                        helmet_det = helmet_model.predict(img_bgr, conf=conf_thr_helmet, iou=iou_thr)
                        triple_det = triple_model.predict(img_bgr, conf=conf_thr_triple, iou=iou_thr)

                        plate_det_raw = detect_plates_full_frame(img_bgr, plate_model, conf=conf_thr_plate, iou=iou_thr, imgsz=960)
                        plate_det = select_plate_detections(plate_det_raw, img_bgr.shape)

                        violations: List[Detection] = []
                        violations += helmet_det
                        violations += triple_det
                        assoc = smart_associate(violations, plate_det)
                        annotated = annotate(img_bgr, helmet_det + triple_det + plate_det)

                    ts_id = str(int(time.time()))
                    out_img_path = os.path.join(MEDIA_DIR, f"annotated_camera_{ts_id}.jpg")
                    save_image(annotated, out_img_path)

                    rows = []
                    for (v, p) in assoc:
                        plate_crop_path = ''
                        plate_text = ''
                        if p is not None:
                            # Expand bbox to capture full two-line plate
                            expanded_bbox = expand_bbox(p.bbox, img_bgr.shape)
                            raw_crop = crop_region(img_bgr, expanded_bbox, tighten=False)
                            tight = tighten_crop(raw_crop)

                            crop_name = f"plate_{ts_id}_{uuid.uuid4().hex[:6]}.jpg"
                            plate_crop_path = os.path.join(PLATES_DIR, crop_name)
                            save_image(tight, plate_crop_path)

                            plate_text, diag = run_hybrid_ocr(tight)

                        rows.append({
                            'timestamp': now_ts(),
                            'input_type': 'camera',
                            'source': 'camera',
                            'frame_index': -1,
                            'violation_type': v.model,
                            'cls_name': v.cls_name,
                            'confidence': round(v.conf, 3),
                            'plate_associated': bool(p is not None),
                            'plate_crop_path': plate_crop_path,
                            'plate_text': plate_text,
                            'annotated_media_path': out_img_path,
                        })

                    write_logs(rows)

                    helmet_count = sum(1 for r in rows if r['violation_type'] == 'helmet')
                    triple_count = sum(1 for r in rows if r['violation_type'] == 'triple')
                    plate_assoc = sum(1 for r in rows if r['plate_associated'])
                    c1.metric("Helmet violations (last run)", helmet_count)
                    c2.metric("Triple violations (last run)", triple_count)
                    c3.metric("Associated plates (last run)", plate_assoc)
                    st.session_state.last_rows = rows

                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Captured photo (annotated)", use_column_width=True)
                    st.download_button("Download annotated", data=image_to_bytes(annotated, 'JPEG'), file_name=os.path.basename(out_img_path), mime='image/jpeg')
                else:
                    st.error("Could not decode camera image.")
            else:
                st.info("Upload media or take a photo to start.")

# ------------------ LOGS TAB ------------------
elif selected == "Logs":
    st.header("Violation logs")

    if os.path.exists(LOG_CSV):
        ensure_log_csv_schema()
        try:
            df = pd.read_csv(LOG_CSV)
        except pd.errors.ParserError:
            df = pd.read_csv(LOG_CSV, on_bad_lines='skip')

        # Ensure plate_text exists (older logs may not have it).
        if 'plate_text' not in df.columns:
            df['plate_text'] = ''
        if 'plate_crop_path' in df.columns and 'plate_text' in df.columns:
            cols = df.columns.tolist()
            # place plate_text immediately after plate_crop_path for readability
            if 'plate_text' in cols and 'plate_crop_path' in cols:
                cols.remove('plate_text')
                insert_at = cols.index('plate_crop_path') + 1
                cols.insert(insert_at, 'plate_text')
                df = df[cols]

        c1, c2, c3 = st.columns(3)
        with c1:
            types = sorted(df['violation_type'].dropna().unique().tolist())
            vfilter = st.multiselect("Violation type", options=types)
        with c2:
            min_conf = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.01)
        with c3:
            assoc_only = st.checkbox("Associated plates only", value=False)

        q = df.copy()
        if vfilter:
            q = q[q['violation_type'].isin(vfilter)]
        try:
            q['confidence'] = pd.to_numeric(q['confidence'], errors='coerce').fillna(0.0)
        except:
            pass
        q = q[q['confidence'] >= min_conf]
        if assoc_only:
            q = q[q['plate_associated'] == True]

        st.dataframe(q, use_container_width=True)
        st.download_button(
            "Download filtered CSV",
            data=q.to_csv(index=False).encode('utf-8'),
            file_name="violation_logs_filtered.csv",
            mime='text/csv'
        )

        if st.button("Download plate crops as ZIP"):
            mem = io.BytesIO()
            with zipfile.ZipFile(mem, 'w', zipfile.ZIP_DEFLATED) as zf:
                for p in q['plate_crop_path'].dropna():
                    if isinstance(p, str) and os.path.exists(p) and len(p):
                        zf.write(p, arcname=os.path.basename(p))
            mem.seek(0)
            st.download_button("Download ZIP", data=mem.getvalue(), file_name="plate_crops.zip", mime="application/zip")

        if st.button("Clear all logs"):
            try:
                os.remove(LOG_CSV)
                st.toast("Logs cleared", icon="🧹")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to clear logs: {e}")

    else:
        st.info("No logs yet. Run detection to populate logs.")

# ------------------ SETTINGS TAB ------------------
elif selected == "Settings":
    st.header("Advanced settings")
    st.write("Customize thresholds in the sidebar. More advanced runtime options can be added here.")
    st.write("Plate model uses your trained model (train8) by default. You can specify a different model path in the sidebar if needed.")

    # ---------------- CLEAN + FINAL SELECTION ----------------
    # Consider *all* candidates (across variants/configs) before picking a final.
    import re

    def is_plausible_plate_text(s: str) -> bool:
        if not s:
            return False
        patterns = [
            r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$",
            r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$",
        ]
        return any(re.fullmatch(p, s) for p in patterns)

    # Keep old single-best outputs for diagnostics (but don't rely on them).
    easy_clean = normalize_plate(easy_text)
    tess_clean = normalize_plate(t_text)
    diagnostics["easy_clean"] = easy_clean
    diagnostics["tess_clean"] = tess_clean

    normalized_candidates: List[str] = []
    try:
        for _, merged, _ in (easy_candidates or []):
            n = normalize_plate(merged)
            if n:
                normalized_candidates.append(n)
        for _, _, txt in (tess_candidates or []):
            n = normalize_plate(txt)
            if n:
                normalized_candidates.append(n)
    except Exception:
        normalized_candidates = [c for c in [easy_clean, tess_clean] if c]

    seen = set()
    candidates = []
    for c in normalized_candidates:
        if c not in seen:
            seen.add(c)
            candidates.append(c)

    final = ""
    valid = [c for c in candidates if is_plausible_plate_text(c)]
    if valid:
        def score(s: str):
            common_series_bonus = 1 if re.fullmatch(r"^[A-Z]{2}[0-9]{2}[A-Z]{2,3}[0-9]{4}$", s) else 0
            length_penalty = abs(len(s) - 10)
            too_long_penalty = 5 if len(s) > 12 else 0
            return (common_series_bonus, -(length_penalty + too_long_penalty), len(s))

        final = max(valid, key=score)
