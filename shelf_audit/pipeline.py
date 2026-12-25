"""The full audit for one image: detect -> crop -> embed -> match -> merge -> report."""
from pathlib import Path

import config
from .detector import ShelfDetector
from .embedder import Embedder
from .matcher import match, to_labels
from .postprocess import (colour_tiebreak, drop_duplicates, merge_split_boxes,
                          smooth_neighbours)
from .references import ReferenceDB
from .report import print_counts, save_outputs
from .utils import crop, read_image
from .visualize import draw


class ShelfAuditor:
    """Load all models once, then call .run(image_path) for as many images as you like."""

    def __init__(self, products_dir: Path = config.PRODUCTS_DIR, embedder: str = config.EMBEDDER,
                 threshold: float | None = None, merge: bool = config.MERGE_SPLIT_BOXES):
        self.detector = ShelfDetector()
        self.embedder = Embedder(embedder)
        self.refs = ReferenceDB(products_dir, self.embedder)
        self.threshold = threshold if threshold is not None else config.THRESHOLDS[embedder]
        self.merge = merge

    def run(self, image_path: Path, out_root: Path = config.OUTPUT_DIR, save_crops=False):
        img = read_image(image_path)
        if img is None:
            print(f"Cannot read image: {image_path}")
            return None
        print(f"\n### {image_path.name}")

        boxes = self.detector(img)
        print(f"Detected boxes: {len(boxes)}")
        emb = self.embedder([crop(img, b) for b in boxes])
        best, score, other = match(emb, self.refs)

        if self.merge and boxes:
            n0 = len(boxes)
            boxes, emb, best, score, other = merge_split_boxes(
                img, boxes, emb, best, score, other, self.embedder, self.refs, self.threshold)
            boxes, emb, best, score, other = drop_duplicates(boxes, emb, best, score, other)
            if len(boxes) != n0:
                print(f"Merged split boxes: {n0} -> {len(boxes)}")

        products = self.refs.products
        labels = to_labels(best, score, other, products, self.threshold,
                           config.other_margin(self.embedder.kind))
        labels = colour_tiebreak(img, boxes, emb, labels, self.refs)
        labels = smooth_neighbours(boxes, emb, labels)
        annotated = draw(img, boxes, labels, products)
        ours = draw(img, boxes, labels, products, only_ours=True)
        out_dir = out_root / image_path.stem
        counts = save_outputs(out_dir, img, annotated, boxes, labels, best, score, products, save_crops,
                              ours=ours)
        print_counts(counts, products, len(boxes))
        print(f"Results: {out_dir}")
        return counts
