"""
Build answer_key_tool.html: a local page to check the program's labels by hand.

  python main.py answer_photos                      # run the photos first
  python tools/build_answer_key.py answer_photos    # then build the page

The page embeds the photos, so do not commit or share it.
"""
import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from shelf_audit.utils import read_image

TEMPLATE = Path(__file__).with_name("answer_key_template.html")


def b64(img, quality=72):
    buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def product_names(folder):
    names = {p.name if p.is_dir() else p.stem for p in folder.iterdir()
             if p.is_dir() or p.suffix.lower() in config.IMG_EXT}
    return sorted(n for n in names if not n.startswith("_"))


def photo_data(path, audit_csv):
    img = read_image(path)
    boxes = []
    with open(audit_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            x1, y1, x2, y2 = box = [int(r[k]) for k in ("x1", "y1", "x2", "y2")]
            crop = img[y1:y2, x1:x2]
            s = 170 / max(crop.shape[:2])
            size = (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s)))
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            boxes.append(dict(id=int(r["id"]), box=box, pred=r["label"], img=b64(crop)))
    if boxes:   # reading order: shelf rows top to bottom, left to right
        heights = sorted(b["box"][3] - b["box"][1] for b in boxes)
        row_h = max(1, heights[len(heights) // 2] * 0.5)
        boxes.sort(key=lambda b: (round((b["box"][1] + b["box"][3]) / 2 / row_h), b["box"][0]))
    t = max(3, img.shape[1] // 500)
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), t)
        cv2.putText(img, str(b["id"]), (x1 + 5, y1 + 14 * t), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * t, (0, 0, 255), t)
    s = 1400 / img.shape[1]
    overview = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return dict(name=path.stem, overview=b64(overview, 70), boxes=boxes)


def main():
    ap = argparse.ArgumentParser(description="Build the answer key page.")
    ap.add_argument("photos", type=Path, help="folder with the photos of the key")
    ap.add_argument("--products", type=Path, default=config.PRODUCTS_DIR)
    ap.add_argument("--outputs", type=Path, default=config.OUTPUT_DIR)
    ap.add_argument("--out", type=Path, default=Path("answer_key_tool.html"))
    a = ap.parse_args()

    photos = []
    for path in sorted(a.photos.iterdir()):
        if path.suffix.lower() not in config.IMG_EXT:
            continue
        audit_csv = a.outputs / path.stem / "audit.csv"
        if audit_csv.exists():
            photos.append(photo_data(path, audit_csv))
        else:
            print(f"{path.name}: no run found at {audit_csv}, skipped")
    if not photos:
        raise SystemExit("No photos with results. Run main.py on this folder first.")
    data = json.dumps(dict(products=product_names(a.products), photos=photos)).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)
    a.out.write_text(html, encoding="utf-8")
    print(f"{a.out}: {len(photos)} photos, {sum(len(p['boxes']) for p in photos)} boxes")


if __name__ == "__main__":
    main()
