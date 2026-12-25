"""Product detector: YOLOv8-L trained on SKU-110K (one class: product)."""
import urllib.request
from pathlib import Path

from ultralytics import YOLO

import config


def ensure_weights(path: Path = config.DETECTOR_FILE, url: str = config.DETECTOR_URL) -> Path:
    """Download the weights once (~88 MB)."""
    if path.exists() and path.stat().st_size > 50_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading detector weights to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


class ShelfDetector:
    def __init__(self, conf=config.DET_CONF, imgsz=config.DET_IMGSZ,
                 min_area=config.DET_MIN_AREA, device=config.DEVICE):
        self.model = YOLO(str(ensure_weights()))
        self.conf, self.imgsz, self.min_area, self.device = conf, imgsz, min_area, device

    def __call__(self, img):
        """Return a list of [x1, y1, x2, y2] boxes."""
        h, w = img.shape[:2]
        res = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, iou=0.5, max_det=1000,
                                 device=self.device, verbose=False)[0]
        boxes = []
        for x1, y1, x2, y2 in res.boxes.xyxy.tolist():
            if (x2 - x1) * (y2 - y1) >= self.min_area * w * h:
                boxes.append([int(x1), int(y1), int(x2), int(y2)])
        return boxes
