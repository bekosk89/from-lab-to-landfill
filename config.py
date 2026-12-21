"""Shared configuration: paths, unified label taxonomy, backbone settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data_raw"          # downloaded public datasets (see tools/get_data.sh)
DATA_OWN = ROOT / "data" / "own"      # YOUR photos: data/own/<class>/<location>_<n>.jpg
CACHE = ROOT / "cache"                # cached feature matrices
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
MODELS = ROOT / "models"

# The 5 target bins required by the CV3 brief.
CLASSES = ["plastic", "glass", "paper", "metal", "food"]

# How each source dataset's folders map onto the 5 bins (None = not used).
# Cardboard is merged into "paper" because both go to the same paper/cardboard
# recycling stream.
LABEL_MAP = {
    "trashnet": {
        "plastic": "plastic", "glass": "glass", "paper": "paper",
        "cardboard": "paper", "metal": "metal", "trash": None,
    },
    "realwaste": {
        "Plastic": "plastic", "Glass": "glass", "Paper": "paper",
        "Cardboard": "paper", "Metal": "metal", "Food Organics": "food",
        "Vegetation": None, "Textile Trash": None, "Miscellaneous Trash": None,
    },
    # Kaggle "Garbage Classification (12 classes)", mostly web-scraped photos
    "garbage12": {
        "plastic": "plastic", "brown-glass": "glass", "green-glass": "glass",
        "white-glass": "glass", "paper": "paper", "cardboard": "paper",
        "metal": "metal", "biological": "food",
        "battery": None, "clothes": None, "shoes": None, "trash": None, "testing": None,
    },
    "trashbox": {
        "plastic": "plastic", "glass": "glass", "paper": "paper",
        "cardboard": "paper", "metal": "metal",
        "e-waste": None, "medical": None,
    },
    # your own photos: folder names must already be one of CLASSES
    "own": {c: c for c in CLASSES},
}

DATASET_DIRS = {
    "trashnet": DATA_RAW / "trashnet_imgs" / "dataset-resized",
    "realwaste": DATA_RAW / "realwaste" / "RealWaste",
    "garbage12": DATA_RAW / "garbage12",
    "trashbox": DATA_RAW / "trashbox",
    "own": DATA_OWN,
}

DATASET_NICE = {
    "trashnet": "TrashNet (studio)",
    "realwaste": "RealWaste (landfill)",
    "garbage12": "Garbage-12 (web)",
    "trashbox": "TrashBox (web)",
    "own": "Own photos",
    "combined": "Combined",
}

# ImageNet-pretrained backbones converted from Caffe to ONNX
# (tools/caffe2onnx_min.py). size, BGR mean, scale, feature output name.
BACKBONES = {
    "squeezenet": dict(file="squeezenet_v1_1.onnx", size=227,
                       mean=(104.0, 117.0, 123.0), scale=1.0,
                       feat="out_fire9_concat"),
    "mobilenet_v1": dict(file="mobilenet_v1.onnx", size=224,
                         mean=(103.94, 116.78, 123.68), scale=0.017,
                         feat="out_pool6"),
    "mobilenet_v2": dict(file="mobilenet_v2.onnx", size=224,
                         mean=(103.94, 116.78, 123.68), scale=0.017,
                         feat="out_pool6"),
}

SEED = 42
N_FOLDS = 5

# Bin colours used in the demo overlay (BGR for OpenCV)
BIN_COLORS = {
    "plastic": (0, 215, 255), "glass": (80, 160, 40), "paper": (200, 120, 20),
    "metal": (160, 160, 160), "food": (30, 90, 140), "other": (172, 127, 238),
    "MANUAL CHECK": (0, 0, 255),
}
