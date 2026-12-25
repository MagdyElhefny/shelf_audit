"""Save CSV, crops and print the per-product counts."""
import csv
import shutil
from collections import Counter
from pathlib import Path

from .utils import crop, write_image


def save_outputs(out_dir: Path, img, annotated, boxes, labels, best, score, products,
                 save_crops=False, ours=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    write_image(out_dir / "audit.jpg", annotated)
    if ours is not None:
        write_image(out_dir / "our_products.jpg", ours)   # only your products marked

    with open(out_dir / "audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "closest_product", "similarity", "x1", "y1", "x2", "y2"])
        for i, (box, lab, b, s) in enumerate(zip(boxes, labels, best, score), 1):
            w.writerow([i, lab, products[b], f"{s:.3f}", *box])

    counts = Counter(labels)
    with open(out_dir / "counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["product", "count"])
        for p in products:
            if not p.startswith("_"):
                w.writerow([p, counts.get(p, 0)])
        w.writerow(["OTHER", counts.get("OTHER", 0)])
        w.writerow(["UNKNOWN", counts.get("UNKNOWN", 0)])
        w.writerow(["TOTAL", len(boxes)])

    unk = out_dir / "unknown"
    shutil.rmtree(unk, ignore_errors=True)
    unk.mkdir()
    crops_dir = out_dir / "crops"
    if save_crops:
        shutil.rmtree(crops_dir, ignore_errors=True)
        crops_dir.mkdir()
    for i, (box, lab, b, s) in enumerate(zip(boxes, labels, best, score), 1):
        if lab == "UNKNOWN":
            write_image(unk / f"{i:04d}_closest-{products[b]}_{s:.2f}.jpg", crop(img, box))
        if save_crops:
            write_image(crops_dir / f"{i:04d}_{lab}.jpg", crop(img, box))
    return counts


def print_counts(counts, products, total):
    print("\n===== Count per product =====")
    for p in products:
        if not p.startswith("_"):
            print(f"{counts.get(p, 0):4d}  {p}")
    print(f"{counts.get('OTHER', 0):4d}  OTHER (products in folders starting with _)")
    print(f"{counts.get('UNKNOWN', 0):4d}  UNKNOWN (matched nothing)")
    print(f"{total:4d}  TOTAL")
