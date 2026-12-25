"""
Score a run against your answer key (answer_key.csv from tools/build_answer_key.py).

  python main.py answer_photos          # run the photos of the key first
  python evaluate.py answer_key.csv                        # compares with outputs/<photo>/audit.csv
  python evaluate.py answer_key.csv --outputs outputs_old  # score an older run

Boxes are matched by position (overlap), so a key stays valid when ids change.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import config

NOT_OURS = {"OTHER", "UNKNOWN"}
BAD = "BAD_BOX"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def group(label):
    return "NOT_OURS" if label in NOT_OURS or label.endswith("_NOT_LISTED") else label


def read_key(path):
    boxes, missed = defaultdict(list), defaultdict(Counter)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["type"] == "missed":
                missed[r["photo"]][r["truth"]] += int(r["count"] or 1)
            elif r["truth"]:   # boxes left without a choice are skipped
                boxes[r["photo"]].append(([int(r[k]) for k in ("x1", "y1", "x2", "y2")], r["truth"]))
    return boxes, missed


def read_run(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [([int(r[k]) for k in ("x1", "y1", "x2", "y2")], r["label"]) for r in csv.DictReader(f)]


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   - "


def main():
    ap = argparse.ArgumentParser(description="Accuracy of a run against an answer key.")
    ap.add_argument("key", type=Path)
    ap.add_argument("--outputs", type=Path, default=config.OUTPUT_DIR)
    a = ap.parse_args()

    key_boxes, key_missed = read_key(a.key)
    tot = Counter()
    truth_count, pred_count = Counter(), Counter()
    confusions = Counter()
    print(f"{'photo':8} {'our cans':>8} {'found':>7} {'right':>7} {'missed':>7} {'wrong product':>13} {'false ours':>10}")
    for photo in sorted(set(key_boxes) | set(key_missed)):
        run_csv = a.outputs / photo / "audit.csv"
        if not run_csv.exists():
            print(f"{photo:8} no run found at {run_csv}, skipped")
            continue
        run = read_run(run_csv)
        used, s = set(), Counter()
        for box, truth in key_boxes[photo]:
            cand = [(iou(box, rb), j) for j, (rb, _) in enumerate(run) if j not in used]
            best = max(cand, default=(0, None))
            pred = run[best[1]][1] if best[0] >= 0.5 else None
            if best[0] >= 0.5:
                used.add(best[1])
            if truth == BAD:
                s["bad"] += 1
                if pred and group(pred) != "NOT_OURS":
                    s["bad_ours"] += 1   # a half can / two cans counted as one of yours
                continue
            t, p = group(truth), group(pred) if pred else None
            if t != "NOT_OURS":
                s["ours"] += 1
                truth_count[t] += 1
                if p is None:
                    s["not_detected"] += 1
                elif p == t:
                    s["right"] += 1
                elif p == "NOT_OURS":
                    s["missed"] += 1
                else:
                    s["wrong"] += 1
                    confusions[(t, p)] += 1
            elif p not in (None, "NOT_OURS"):
                s["false"] += 1
                confusions[("NOT_OURS", p)] += 1
        for prod, n in key_missed[photo].items():
            if prod and group(prod) != "NOT_OURS":
                s["ours"] += n
                s["not_detected"] += n
                truth_count[prod] += n
        for j, (_, lab) in enumerate(run):
            if group(lab) != "NOT_OURS":
                pred_count[lab] += 1
                if j not in used:
                    s["extra_ours"] += 1   # a box the key does not have (other run settings)
        found = s["ours"] - s["not_detected"]
        print(f"{photo:8} {s['ours']:8} {found:7} {s['right']:7} {s['missed']:7} {s['wrong']:13} {s['false']:10}")
        tot += s

    ours, right = tot["ours"], tot["right"]
    found = ours - tot["not_detected"]
    said_ours = right + tot["wrong"] + tot["false"] + tot["bad_ours"] + tot["extra_ours"]
    print("\n===== Summary =====")
    print(f"Detection: {found} of {ours} of your cans got a box ({pct(found, ours)}), "
          f"{tot['bad']} bad boxes")
    if not any(key_missed.values()):
        print("  (no missed products were entered in the key, so cans with no box at all "
              "are not counted here)")
    print(f"Recognition: {right} of {found} detected cans named right ({pct(right, found)})")
    print(f"End to end (recall): {pct(right, ours)} of your cans counted as the right product")
    print(f"Precision: {pct(right, said_ours)} of boxes the program called yours were right")
    print(f"  missed as OTHER/UNKNOWN: {tot['missed']}, wrong product: {tot['wrong']}, "
          f"competitor counted as yours: {tot['false']}, bad box counted as yours: "
          f"{tot['bad_ours']}" + (f", boxes not in the key: {tot['extra_ours']}" if tot['extra_ours'] else ""))

    print("\n===== Count per product (all key photos) =====")
    print(f"{'product':45} {'true':>5} {'counted':>8}")
    err = 0
    for p in sorted(set(truth_count) | set(pred_count)):
        err += abs(truth_count[p] - pred_count[p])
        print(f"{p[:45]:45} {truth_count[p]:5} {pred_count[p]:8}")
    print(f"Count error: {err} cans off out of {sum(truth_count.values())}")

    if confusions:
        print("\n===== Most common mix-ups (true -> said) =====")
        for (t, p), n in confusions.most_common(10):
            print(f"{n:4}  {t} -> {p}")


if __name__ == "__main__":
    main()
