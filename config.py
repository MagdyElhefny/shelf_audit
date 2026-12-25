"""All settings in one place. Edit paths here instead of typing them every run."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# --- folders -----------------------------------------------------------------
PRODUCTS_DIR = PROJECT_DIR / "products"             # reference images of your products
OUTPUT_DIR = PROJECT_DIR / "outputs"                # results go here
MODELS_DIR = PROJECT_DIR / "models"                 # detector weights are downloaded here

# --- detector (YOLOv8-L trained on SKU-110K, no training needed) --------------
DETECTOR_URL = "https://huggingface.co/sbfisher/yolov8l-sku110k/resolve/main/best_imgsz640.pt"
DETECTOR_FILE = MODELS_DIR / "yolov8l_sku110k.pt"
DET_CONF = 0.25          # detection confidence
DET_IMGSZ = 640          # 640 works best for this model
DET_MIN_AREA = 0.0005    # drop boxes smaller than this fraction of the image
DEVICE = "cpu"           # "cuda" if you have an NVIDIA GPU

# --- embedding / matching -----------------------------------------------------
EMBEDDER = "clip"        # "clip" (best in tests), "siglip2", "dinov2", or "both"
EMBEDDER_MODELS = {
    "clip": "openai/clip-vit-base-patch16",   # B/16 beat B/32 and L/14 in tests
    "dinov2": "facebook/dinov2-base",
    # Optional: finds more blurry products but counts more competitors as
    # yours. First run downloads about 1.5 GB.
    "siglip2": "google/siglip2-base-patch16-224",
}
THRESHOLDS = {"clip": 0.82, "siglip2": 0.80, "both": 0.65, "dinov2": 0.55}   # below -> UNKNOWN
# A crop is counted as your product only if it beats the best "_Other" reference
# by at least this much; otherwise it is OTHER (look-alike competitor).
OTHER_MARGIN = 0.04
OTHER_MARGINS = {"siglip2": 0.03}   # per-model margin where it differs (measured on the answer key)


def other_margin(kind):
    return OTHER_MARGINS.get(kind, OTHER_MARGIN)

# A box almost identical to its shelf neighbour (cosine >= this) gets the neighbour's
# product. Set to 1.01 to turn the neighbour check off.
NEIGHBOUR_SIM = 0.95
# Colour check for look-alikes (same can, different scent: Lavender/Jasmine/Vanilla...).
# When other products score within COLOUR_WINDOW of the best CLIP match, the one whose
# label colours fit the crop clearly better (by COLOUR_MARGIN) wins. COLOUR_WINDOW = 0 turns it off.
COLOUR_WINDOW = 0.03
COLOUR_MARGIN = 0.10

# --- merging split cartons ----------------------------------------------------
MERGE_SPLIT_BOXES = True
MERGE_ASPECT_TOLERANCE = 1.3   # merged box shape must be within 30% of the reference shape

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
