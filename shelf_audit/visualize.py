"""Draw labelled boxes and a counts legend."""
from collections import Counter

import cv2
import numpy as np

UNKNOWN_COLOR = (0, 0, 255)
OTHER_COLOR = (160, 160, 160)


def label_color(label, products):
    if label == "UNKNOWN":
        return UNKNOWN_COLOR
    if label == "OTHER":
        return OTHER_COLOR
    return color_for(products.index(label))


def color_for(i):
    rng = np.random.default_rng(i * 7919 + 3)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def short(name, n=14):
    return name if len(name) <= n else name[:n]


def is_ours(label):
    return label not in ("UNKNOWN", "OTHER")


def draw(img, boxes, labels, products, only_ours=False):
    """Boxes + legend. only_ours=True: show just your products (no OTHER/UNKNOWN)
    and fade the rest of the photo so they stand out."""
    if only_ours:
        keep = [i for i, lab in enumerate(labels) if is_ours(lab)]
        ids = [i + 1 for i in keep]                      # same ids as audit.csv
        boxes, labels = [boxes[i] for i in keep], [labels[i] for i in keep]
        out = cv2.addWeighted(img, 0.45, np.full_like(img, 255), 0.55, 0)
        for x1, y1, x2, y2 in boxes:                     # products stay at full colour
            out[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    else:
        ids = list(range(1, len(boxes) + 1))
        out = img.copy()
    k = max(1.0, max(img.shape[:2]) / 1900)   # scale text/lines for big photos
    t = max(1, int(round(k)))
    for i, (x1, y1, x2, y2), lab in zip(ids, boxes, labels):
        col = label_color(lab, products)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 * t)
        txt = f"{i}:{short(lab)}"
        org = (x1 + 2, y1 + int(16 * k))
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, (0, 0, 0), 3 * t)
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, col, t)

    # Counts legend on a white side panel so it does not hide products.
    counts = Counter(labels)
    panel = np.full((out.shape[0], int(560 * k), 3), 255, np.uint8)
    y = int(40 * k)
    title = f"YOUR PRODUCTS: {len(boxes)}" if only_ours else f"TOTAL: {len(boxes)}"
    cv2.putText(panel, title, (int(15 * k), y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * k, (0, 0, 0), 2 * t)
    for name, c in counts.most_common():
        y += int(34 * k)
        col = label_color(name, products)
        cv2.rectangle(panel, (int(15 * k), y - int(18 * k)), (int(35 * k), y + int(2 * k)), col, -1)
        cv2.putText(panel, f"{c:3d}  {short(name, 34)}", (int(45 * k), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (0, 0, 0), 2 * t)
    return cv2.hconcat([out, panel])
