"""Reference product images.

Two layouts work (they can be mixed):
  products/Brand_Rose_300Ml.jpg                   -> product = file name
  products/Brand_Rose_300Ml/front.jpg, crop2.jpg  -> product = folder name
  products/_Other_Brand/                       -> name starting with "_" = not tracked,
                                                  counted as OTHER (stops look-alikes
                                                  being counted as your products)
"""
import pickle
import sys
from pathlib import Path

import numpy as np

import config
from .utils import colour_hist, read_image


class ReferenceDB:
    def __init__(self, folder: Path, embedder):
        self.names, images, keys = self._load(folder)
        self.products = sorted(set(self.names))
        self.emb = self._embed_cached(images, keys, embedder)
        self.hist = [colour_hist(im) for im in images]
        # Typical width/height of each product, used when merging split boxes.
        self.aspect = {p: float(np.median([im.shape[1] / im.shape[0]
                                           for n, im in zip(self.names, images) if n == p]))
                       for p in self.products}
        print(f"Reference products: {len(self.products)} ({len(images)} images incl. variants)")

    @staticmethod
    def _load(folder: Path):
        if not folder.exists():
            sys.exit(f"Products folder not found: {folder}")
        names, images, keys = [], [], []
        for p in sorted(folder.iterdir()):
            if p.is_dir():
                files, label = sorted(q for q in p.iterdir() if q.suffix.lower() in config.IMG_EXT), p.name
            elif p.suffix.lower() in config.IMG_EXT:
                files, label = [p], p.stem
            else:
                continue
            for f in files:
                im = read_image(f)
                if im is None:
                    print(f"  skipped unreadable image: {f}")
                    continue
                h, w = im.shape[:2]
                # Original + slightly tighter crop (shelf crops are often cut a bit).
                st = f.stat()
                for k, v in enumerate((im, im[int(h * .05):int(h * .95), int(w * .05):int(w * .95)])):
                    names.append(label)
                    images.append(v)
                    keys.append((str(f.resolve()), st.st_size, st.st_mtime_ns, k))
        if not images:
            sys.exit(f"No product images found in {folder}")
        return names, images, keys

    @staticmethod
    def _embed_cached(images, keys, embedder):
        """Embed only new or changed reference images; the rest come from a cache file
        (so a big products folder does not slow down every run)."""
        path = config.MODELS_DIR / f"ref_cache_{getattr(embedder, 'kind', 'emb')}.pkl"
        cache = {}
        if path.exists():
            try:
                cache = pickle.loads(path.read_bytes())
            except Exception:
                cache = {}
        todo = [i for i, k in enumerate(keys) if k not in cache]
        if todo:
            print(f"Embedding {len(todo)} new/changed reference images ...")
            for i, e in zip(todo, embedder([images[i] for i in todo])):
                cache[keys[i]] = e
            keep = set(keys)   # forget deleted images
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps({k: v for k, v in cache.items() if k in keep}))
        return np.stack([cache[k] for k in keys])
