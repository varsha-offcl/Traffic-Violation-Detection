import os
import io
import time
import math
import uuid
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# Optional imports which may fail depending on model type
try:
    from ultralytics import YOLO as YOLOv8
except Exception:
    YOLOv8 = None  # type: ignore

import torch


@dataclass
class Detection:
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    conf: float
    cls_name: str
    model: str  # which model produced it: 'helmet', 'triple', 'plate'


class UniversalYOLO:
    """
    Wrapper that tries to load weights with Ultralytics YOLOv8 first,
    then falls back to YOLOv5 via torch.hub if needed.
    Provides a unified .predict(image) -> list[Detection] API.
    """

    def __init__(self, weights_path: str, model_tag: str, device: Optional[str] = None):
        self.weights_path = weights_path
        self.model_tag = model_tag
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backend = None  # 'v8' or 'v5'
        self.model = None
        self.names = None
        self._load_model()

    def _load_model(self):
        # Try YOLOv8
        if YOLOv8 is not None:
            try:
                self.model = YOLOv8(self.weights_path)
                # Try a dry run to fetch names
                self.names = self.model.names if hasattr(self.model, 'names') else None
                self.backend = 'v8'
                return
            except Exception:
                pass
        # Fallback to YOLOv5 via torch.hub
        try:
            self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=self.weights_path, trust_repo=True)
            self.model.to(self.device)
            self.names = self.model.names
            self.backend = 'v5'
        except Exception as e:
            raise RuntimeError(
                f"Could not load model weights at {self.weights_path}. "
                f"Tried YOLOv8 and YOLOv5 backends. Root cause: {e}"
            )

    def predict(self, image_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> List[Detection]:
        if self.backend == 'v8':
            results = self.model.predict(source=image_bgr, conf=conf, iou=iou, verbose=False, device=self.device)
            dets: List[Detection] = []
            for r in results:
                boxes = r.boxes.cpu().numpy()
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes.xyxy[i]
                    score = float(boxes.conf[i])
                    cls_id = int(boxes.cls[i])
                    name = r.names.get(cls_id, str(cls_id))
                    dets.append(Detection((float(x1), float(y1), float(x2), float(y2)), score, name, self.model_tag))
            return dets
        elif self.backend == 'v5':
            results = self.model(image_bgr, size=640)
            dets: List[Detection] = []
            for *xyxy, conf, cls in results.xyxy[0].cpu().numpy():
                x1, y1, x2, y2 = map(float, xyxy)
                score = float(conf)
                cls_id = int(cls)
                name = self.names[cls_id] if self.names and cls_id < len(self.names) else str(cls_id)
                dets.append(Detection((x1, y1, x2, y2), score, name, self.model_tag))
            return dets
        else:
            raise RuntimeError("Model not loaded")


# Geometry helpers

def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    a_area = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = a_area + b_area - inter_area + 1e-6
    return inter_area / union


def center_distance(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax = (a[0] + a[2]) / 2.0
    ay = (a[1] + a[3]) / 2.0
    bx = (b[0] + b[2]) / 2.0
    by = (b[1] + b[3]) / 2.0
    return math.hypot(ax - bx, ay - by)


# Annotation

def draw_bbox(img: np.ndarray, box: Tuple[float, float, float, float], color=(0, 255, 0), label: Optional[str] = None):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def annotate(image_bgr: np.ndarray, detections: List[Detection]) -> np.ndarray:
    out = image_bgr.copy()
    color_map = {
        'helmet': (0, 165, 255),  # orange
        'triple': (0, 0, 255),    # red
        'plate': (0, 255, 0),     # green
    }
    for d in detections:
        col = color_map.get(d.model, (255, 255, 0))
        label = f"{d.model}:{d.cls_name} {d.conf:.2f}"
        draw_bbox(out, d.bbox, col, label)
    return out


# Association and logging

def associate_violations_with_plates(
    violations: List[Detection],
    plates: List[Detection],
    iou_thresh: float = 0.1,
    dist_thresh: float = 150.0,
) -> List[Tuple[Detection, Optional[Detection]]]:
    pairs: List[Tuple[Detection, Optional[Detection]]] = []
    for v in violations:
        best = None
        best_score = -1.0
        for p in plates:
            iou = iou_xyxy(v.bbox, p.bbox)
            dist = center_distance(v.bbox, p.bbox)
            score = iou - (dist / 1000.0)  # prefer overlap, penalize distance
            if iou >= iou_thresh or dist <= dist_thresh:
                if score > best_score:
                    best_score = score
                    best = p
        pairs.append((v, best))
    return pairs


def crop_region(image_bgr: np.ndarray, box: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(max(0, min(v, w if i % 2 == 0 else h))) for i, v in enumerate(box)]
    return image_bgr[y1:y2, x1:x2]


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_image(image_bgr: np.ndarray, path: str):
    ensure_dir(os.path.dirname(path))
    cv2.imwrite(path, image_bgr)


def image_to_bytes(image_bgr: np.ndarray, format: str = 'PNG') -> bytes:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format=format)
    return buf.getvalue()


def now_ts() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')
