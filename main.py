"""
Shelf audit - command line entry point.

Examples (VS Code terminal, venv active, inside this folder):
  python main.py shelves/shelf1.jpg
  python main.py shelves                 # every image in the folder
  python main.py shelf1.jpg --save-crops                    # dump all crops to build references
  python main.py shelf1.jpg --embedder both --threshold 0.7
  python main.py shelves --detect-only  # boxes only, no product matching
"""
import argparse
from pathlib import Path

import config
from shelf_audit.utils import read_image, write_image


def detect_only(images, out_root: Path):
    """Run just the YOLO detector and save the boxes (useful to judge detection alone)."""
    import csv

    import cv2

    from shelf_audit.detector import ShelfDetector

    detector = ShelfDetector()
    for img_path in images:
        img = read_image(img_path)
        if img is None:
            print(f"Cannot read image: {img_path}")
            continue
        boxes = detector(img)
        out_dir = out_root / img_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        vis = img.copy()
        thick = max(2, img.shape[1] // 800)
        for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), thick)
            cv2.putText(vis, str(i), (x1 + 4, y1 + 12 * thick), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * thick, (0, 0, 255), thick)
        write_image(out_dir / "detected.jpg", vis)
        with open(out_dir / "boxes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "x1", "y1", "x2", "y2"])
            w.writerows([i, *b] for i, b in enumerate(boxes, 1))
        print(f"{img_path.name}: {len(boxes)} boxes -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Count products per SKU on shelf photos.")
    ap.add_argument("input", type=Path, help="a shelf image or a folder of shelf images")
    ap.add_argument("--products", type=Path, default=config.PRODUCTS_DIR)
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    ap.add_argument("--embedder", choices=["clip", "siglip2", "dinov2", "both"], default=config.EMBEDDER)
    ap.add_argument("--threshold", type=float, default=None,
                    help="min similarity to accept a match (default from config.py)")
    ap.add_argument("--save-crops", action="store_true",
                    help="save every crop (copy good ones into the products folder)")
    ap.add_argument("--no-merge", action="store_true", help="do not merge split boxes")
    ap.add_argument("--detect-only", action="store_true",
                    help="only run the detector (no CLIP, no products folder): "
                         "writes outputs/<photo>/detected.jpg and boxes.csv")
    a = ap.parse_args()

    if a.input.is_dir():
        images = sorted(p for p in a.input.iterdir() if p.suffix.lower() in config.IMG_EXT
                        and not p.stem.endswith("_detected"))   # skip shelf_detect.py output
    else:
        images = [a.input]
    if not images:
        raise SystemExit(f"No images found in {a.input}")

    if a.detect_only:
        detect_only(images, a.out)
        return

    from shelf_audit.pipeline import ShelfAuditor   # loads CLIP, only needed for matching
    auditor = ShelfAuditor(a.products, a.embedder, a.threshold, merge=not a.no_merge)
    for img_path in images:
        auditor.run(img_path, a.out, save_crops=a.save_crops)


if __name__ == "__main__":
    main()
