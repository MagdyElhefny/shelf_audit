"""Cosine matching of crop embeddings against the reference products."""
import numpy as np


def match(crop_emb, refs):
    """Per crop: best TRACKED product index, its score, and the best "_Other" score.
    (score = max cosine over that product's reference images)"""
    sims = crop_emb @ refs.emb.T
    per_prod = np.full((len(crop_emb), len(refs.products)), -1.0)
    for j, name in enumerate(refs.names):
        k = refs.products.index(name)
        per_prod[:, k] = np.maximum(per_prod[:, k], sims[:, j])
    tracked = [k for k, p in enumerate(refs.products) if not is_other(p)]
    others = [k for k, p in enumerate(refs.products) if is_other(p)]
    sub = per_prod[:, tracked]
    best = np.array(tracked)[sub.argmax(1)]
    score = sub.max(1)
    other_score = per_prod[:, others].max(1) if others else np.full(len(crop_emb), -1.0)
    return best, score, other_score


OTHER = "OTHER"
UNKNOWN = "UNKNOWN"


def is_other(product: str) -> bool:
    """Names starting with "_" are products you do NOT track (competitors etc.).
    They are still useful: look-alikes match them instead of being miscounted."""
    return product.startswith("_")


def to_labels(best, score, other_score, products, threshold, margin):
    labels = []
    for b, s, o in zip(best, score, other_score):
        if s - o < margin and o >= threshold:
            labels.append(OTHER)       # looks as much like a competitor as like yours
        elif s < threshold or s - o < margin:
            labels.append(UNKNOWN)
        else:
            labels.append(products[b])
    return labels
