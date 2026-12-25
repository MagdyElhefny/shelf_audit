"""Image embeddings with pretrained CLIP / DINOv2 (no training)."""
import cv2
import numpy as np
import torch

import config


def to_square_rgb(bgr):
    """Pad to a square on white (like product pack shots) and convert to RGB."""
    h, w = bgr.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s, 3), 255, np.uint8)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = bgr
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class _SingleEmbedder:
    def __init__(self, kind: str):
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
        self.kind = kind
        name = config.EMBEDDER_MODELS[kind]
        print(f"Loading embedding model {name} ...")
        if kind == "clip":
            self.model = CLIPModel.from_pretrained(name).eval()
            self.proc = CLIPProcessor.from_pretrained(name)
        elif kind == "siglip2":
            self.model = AutoModel.from_pretrained(name).eval()
            self.proc = AutoImageProcessor.from_pretrained(name)   # images only: no tokenizer needed
        else:
            self.model = AutoModel.from_pretrained(name).eval()
            self.proc = AutoImageProcessor.from_pretrained(name)

    @torch.inference_mode()
    def __call__(self, bgr_list, batch=32):
        out = []
        for i in range(0, len(bgr_list), batch):
            ims = [to_square_rgb(b) for b in bgr_list[i:i + batch]]
            if self.kind in ("clip", "siglip2"):
                x = self.proc(images=ims, return_tensors="pt")
                f = self.model.get_image_features(pixel_values=x["pixel_values"])
                if not torch.is_tensor(f):  # some transformers versions return an output object
                    f = f.pooler_output
            else:
                # Feed the whole padded square (no center crop that would cut the product).
                x = self.proc(images=ims, return_tensors="pt",
                              do_center_crop=False, size={"height": 224, "width": 224})
                o = self.model(**x).last_hidden_state
                f = torch.cat([o[:, 0], o[:, 1:].mean(1)], dim=1)  # CLS + mean patch
            out.append(torch.nn.functional.normalize(f, dim=1))
        return torch.cat(out).numpy()


class Embedder:
    """Returns L2-normalised vectors, so dot product = cosine similarity."""

    def __init__(self, kind: str = config.EMBEDDER):
        self.kind = kind
        self.parts = [_SingleEmbedder("clip"), _SingleEmbedder("dinov2")] if kind == "both" \
            else [_SingleEmbedder(kind)]

    def __call__(self, bgr_list):
        if not bgr_list:
            return np.zeros((0, 1), np.float32)
        vecs = [p(bgr_list) for p in self.parts]
        # Concat of normalised parts / sqrt(n) -> cosine = mean of the parts' cosines.
        return np.concatenate(vecs, 1) / np.sqrt(len(vecs))
