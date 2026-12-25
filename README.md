# Shelf Audit (count products per SKU, no training)

Pipeline: **detect** (YOLOv8-L trained on SKU-110K) → **crop** → **embed** (CLIP) →
**match** against your product images → **merge** split cartons → **count + report**.

## Project layout
```
shelf-audit/
├── main.py                 # command line entry point
├── config.py               # ALL settings (paths, thresholds, model names)
├── evaluate.py             # accuracy against a hand-checked answer key
├── requirements.txt
├── tools/                  # builds the answer key page
├── products/               # your reference images (not in the repo)
├── models/                 # detector weights are downloaded here on first run
├── outputs/<image name>/   # results for each shelf photo
└── shelf_audit/
    ├── detector.py         # YOLO SKU-110K detector + weights download
    ├── embedder.py         # CLIP / DINOv2 image embeddings
    ├── references.py       # loads your products folder
    ├── matcher.py          # cosine matching + UNKNOWN threshold
    ├── postprocess.py      # merge split cartons, drop duplicate boxes
    ├── visualize.py        # boxes + counts legend
    ├── report.py           # CSV files, crops, printed counts
    ├── pipeline.py         # ShelfAuditor: ties everything together
    └── utils.py            # unicode-safe image read/write, crop
```

## Setup (once)
```
git clone https://github.com/MagdyElhefny/shelf-audit.git
cd shelf-audit
pip install -r requirements.txt
```
First run downloads the detector (~88 MB) into `models/` and CLIP (~600 MB) into the
Hugging Face cache. After that it works offline.

## Run
```
python main.py shelves/shelf1.jpg     # one photo
python main.py shelves                # every photo in a folder
python main.py shelf1.jpg --save-crops                 # also save every crop
python main.py shelf1.jpg --embedder both              # CLIP + DINOv2 (slower)
python main.py shelf1.jpg --embedder siglip2           # optional SigLIP 2 model (see below)
python main.py shelf1.jpg --threshold 0.75             # accept weaker matches
python main.py shelves --detect-only  # detector only: no CLIP, no products
```
`--detect-only` writes `outputs/<photo>/detected.jpg` (numbered boxes) and `boxes.csv`.
Use it to judge the detector on its own (missed or merged products) before blaming matching.

Reference images are embedded once and kept in `models/ref_cache_clip.pkl`; only new or
changed images in `products/` are embedded on the next run. Delete that file to rebuild it.
Files ending in `_detected` are skipped in a folder run.

## Outputs (`outputs/<image name>/`)
| file | what |
|---|---|
| `audit.jpg` | photo with labelled boxes + counts panel |
| `our_products.jpg` | only YOUR products marked (no OTHER / UNKNOWN), rest of the photo faded |
| `counts.csv` | count per product, UNKNOWN, TOTAL |
| `audit.csv` | every box: label, closest product, similarity, coordinates |
| `unknown/` | crops that matched nothing (file name shows closest product + score) |
| `crops/` | every crop (only with `--save-crops`) |

## Products folder (`config.PRODUCTS_DIR`)
Both layouts work and can be mixed:
```
products/Brand_Rose_300Ml.jpg                  -> product = file name
products/Brand_Rose_300Ml/crop1.jpg, crop2.jpg -> product = folder name
```
**Most important tip:** references must look like the product on the shelf (same pack
design, front view). Best results: run once with `--save-crops`, then copy 1–3 good
crops of each product into a folder named after it.

## Competitors: `_Other_*` folders (important)
The matcher only knows what is in `products`. Anything else on the shelf gets
compared to your products, and a look-alike (another brand's gel can vs yours) can
score high. So put look-alike competitor products in folders whose name starts
with `_`, e.g. `products/_Other_Brand_Gel_Can/`. They are counted as **OTHER**,
and a crop is counted as your product only if it beats every `_Other` reference
by `OTHER_MARGIN` (config.py). Every new store/shelf type: run once, look at the
wrong boxes, and add 1–3 crops of each competitor to an `_Other_*` folder.

## Tuning (config.py)
- `THRESHOLDS` – raise if wrong products get accepted, lower if too many UNKNOWN.
- `DET_CONF` – lower to catch more boxes, raise to remove false boxes.
- `DEVICE = "cuda"` if you have an NVIDIA GPU.
- `MERGE_SPLIT_BOXES = False` to switch off carton merging.
- `COLOUR_WINDOW` / `COLOUR_MARGIN` – colour check for same-design cans of different scents
  (Lavender purple, Jasmine green, Vanilla yellow). `COLOUR_WINDOW = 0` switches it off.
- `--embedder siglip2` – optional newer image model (first run downloads about 1.5 GB,
  same speed per photo as CLIP). It finds more blurry products but counts more competitors
  as yours. Its threshold/margin are `THRESHOLDS["siglip2"]` and `OTHER_MARGINS`.
- `NEIGHBOUR_SIM` – a box that looks almost identical to the box next to it on the shelf gets
  that box's product (only for UNKNOWN/OTHER boxes). `1.01` switches it off.

## Glare and angled products

If a product is missed because of light reflection or because it stands at an angle,
open `outputs/<photo>/unknown/`, find its crop and copy it into that product's folder in
`products/`. Next run it is recognised. Do the same for competitors (into a `_Other_...`
folder), but only for competitors that look clearly different from your products: a
competitor folder that looks like your product can steal your real matches.

Promo packs (2+1 FREE): the detector sees each can of the pack, so a 2+1 pack counts as 3
cans of that scent. Do NOT add crops of promo packs (with the yellow sticker and the green
cap) as references: in tests they pulled other scents to the wrong product. The colour
check handles them instead.

## Measuring accuracy
```
python main.py answer_photos
python tools/build_answer_key.py answer_photos          # writes answer_key_tool.html
# open the page, fix the wrong labels, download answer_key.csv
python evaluate.py answer_key.csv
```

## Data
Photos, reference images, results, answer keys and model weights are not in this repo
(see `.gitignore`). Put your own reference images in `products/` before the first run.
