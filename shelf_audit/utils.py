from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path):
    """cv2.imread that also works with Arabic/unicode paths on Windows."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write_image(path: Path, img) -> None:
    """cv2.imwrite that also works with unicode paths on Windows."""
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img)
    if ok:
        buf.tofile(str(path))


def crop(img, box):
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2]


def colour_hist(img):
    """Hue/saturation histogram of the label area (middle of the pack: skips cap, promo
    stickers on top and the shelf edge). Used to tell same-shaped scents apart."""
    h, w = img.shape[:2]
    body = img[int(h * .35):int(h * .9), int(w * .15):int(w * .85)]
    if body.size == 0:
        body = img
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)
    return hist
