"""Fix detector mistakes using the matching results."""
import cv2
import numpy as np

import config
from .matcher import OTHER, UNKNOWN, is_other, match
from .utils import colour_hist, crop


def merge_split_boxes(img, boxes, emb, best, score, other, embedder, refs, threshold,
                      tol=config.MERGE_ASPECT_TOLERANCE):
    """Merge left/right neighbours (e.g. a carton seen as 2 boxes) when the merged crop
    matches a product confidently, better than both halves, and has that product's shape."""
    boxes = [list(b) for b in boxes]
    seen = {}   # union box -> its match; the loop restarts after each merge, so pairs repeat
    changed = True
    while changed:
        changed = False
        order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
        for a in order:
            ax1, ay1, ax2, ay2 = boxes[a]
            ah, aw = ay2 - ay1, ax2 - ax1
            cands = [b for b in order if b != a
                     and boxes[b][0] >= ax1 + aw * 0.5                       # to the right
                     and boxes[b][0] - ax2 < 0.15 * aw                       # touching
                     and min(ay2, boxes[b][3]) - max(ay1, boxes[b][1]) > 0.8 * ah  # same row
                     and abs((boxes[b][3] - boxes[b][1]) - ah) < 0.15 * ah]  # same height
            if not cands:
                continue
            b = min(cands, key=lambda i: boxes[i][0])
            u = [min(ax1, boxes[b][0]), min(ay1, boxes[b][1]),
                 max(ax2, boxes[b][2]), max(ay2, boxes[b][3])]
            key = tuple(u)
            if key not in seen:
                ue = embedder([crop(img, u)])
                seen[key] = (ue, *match(ue, refs))
            ue, ub, us, uo = seen[key]
            u_ar = (u[2] - u[0]) / max(1, u[3] - u[1])
            same_shape = abs(np.log(u_ar / refs.aspect[refs.products[ub[0]]])) < np.log(tol)
            confident = us[0] >= threshold and us[0] - uo[0] >= config.other_margin(getattr(embedder, "kind", ""))
            if same_shape and confident and us[0] > max(score[a], score[b]) + 0.02:
                boxes[a], emb[a], best[a], score[a], other[a] = u, ue[0], ub[0], us[0], uo[0]
                del boxes[b]
                emb, best, score, other = (np.delete(emb, b, 0), np.delete(best, b),
                                           np.delete(score, b), np.delete(other, b))
                changed = True
                break
    return boxes, emb, best, score, other


def drop_duplicates(boxes, emb, best, score, other, overlap=0.7):
    """Remove boxes mostly covered by a better-scoring box."""
    keep = []
    for i in np.argsort(-score):
        x1, y1, x2, y2 = boxes[i]
        ai = (x2 - x1) * (y2 - y1)
        dup = False
        for j in keep:
            X1, Y1, X2, Y2 = boxes[j]
            inter = max(0, min(x2, X2) - max(x1, X1)) * max(0, min(y2, Y2) - max(y1, Y1))
            if inter > overlap * min(ai, (X2 - X1) * (Y2 - Y1)):
                dup = True
                break
        if not dup:
            keep.append(i)
    keep.sort()
    return [boxes[i] for i in keep], emb[keep], best[keep], score[keep], other[keep]


def _row_neighbours(boxes):
    """Left/right neighbour of each box on the same shelf row (None if there is none)."""
    left, right = [None] * len(boxes), [None] * len(boxes)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        h, w = y2 - y1, x2 - x1
        cands = [j for j, b in enumerate(boxes) if j != i
                 and b[0] >= x1 + 0.5 * w and b[0] - x2 < 0.3 * w            # just to the right
                 and min(y2, b[3]) - max(y1, b[1]) > 0.6 * h                  # same row
                 and abs((b[3] - b[1]) - h) < 0.25 * h]                       # similar height
        if cands:
            j = min(cands, key=lambda k: boxes[k][0])
            right[i], left[j] = j, i
    return left, right


def smooth_neighbours(boxes, emb, labels, sim=config.NEIGHBOUR_SIM, passes=3):
    """Shelves show the same product side by side. A box that looks almost identical
    (cosine >= sim) to its neighbour takes the neighbour's product when:
      - it is UNKNOWN/OTHER and a near-identical neighbour is one of your products, or
      - both neighbours agree on another of your products and both look near-identical."""
    labels = list(labels)
    if len(boxes) < 2:
        return labels
    left, right = _row_neighbours(boxes)
    ours = lambda lab: lab not in ("UNKNOWN", "OTHER")
    changed = 0
    for _ in range(passes):
        new = list(labels)
        for i in range(len(boxes)):
            nb = [(float(emb[i] @ emb[j]), labels[j]) for j in (left[i], right[i])
                  if j is not None and ours(labels[j])]
            close = [(s, lab) for s, lab in nb if s >= sim]
            if not close:
                continue
            if not ours(labels[i]):
                new[i] = max(close)[1]
            elif len(close) == 2 and close[0][1] == close[1][1] != labels[i]:
                new[i] = close[0][1]
        step = sum(a != b for a, b in zip(new, labels))
        labels, changed = new, changed + step
        if not step:
            break
    if changed:
        print(f"Neighbour check relabelled {changed} box(es)")
    return labels


def colour_tiebreak(img, boxes, emb, labels, refs,
                    window=config.COLOUR_WINDOW, margin=config.COLOUR_MARGIN):
    """CLIP sees shape and layout well but colour weakly, so same-design cans of different
    scents (purple Lavender, green Jasmine, yellow Vanilla) can swap. Among your products
    scoring within `window` of the best match, pick the one whose reference colours fit
    the crop better by at least `margin`."""
    labels = list(labels)
    if window <= 0 or not boxes:
        return labels
    sims = emb @ refs.emb.T
    names = np.array(refs.names)
    changed = 0
    for i, lab in enumerate(labels):
        if lab in (OTHER, UNKNOWN):
            continue
        per = {}
        for n, v in zip(names, sims[i]):
            if not is_other(n):
                per[n] = max(per.get(n, -1.0), float(v))
        top = max(per.values())
        cands = [n for n, v in per.items() if v >= top - window]
        if len(cands) < 2:
            continue
        h = colour_hist(crop(img, boxes[i]))
        fit = {n: max(cv2.compareHist(h, refs.hist[j], cv2.HISTCMP_INTERSECT)
                      for j in np.flatnonzero(names == n)) for n in cands}
        best = max(fit, key=fit.get)
        if best != lab and fit[best] - fit.get(lab, 0.0) >= margin:
            labels[i] = best
            changed += 1
    if changed:
        print(f"Colour check relabelled {changed} box(es)")
    return labels
