"""Shared settings for CLARITY: paths, model, sizes and decision thresholds.

Import from here instead of rebuilding paths in each module:

    from clarity.config import DATA, CARDS, FAISS_FILE, TOP_K
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------- repository
ROOT = Path(__file__).resolve().parents[1]      # repository root (clarity/config.py -> ..)
ENV_PATH = ROOT / ".env"                        # optional HF_TOKEN for model downloads; ignored by Git

# --------------------------------------------------------------------------- card data
DATA = Path(os.environ.get("CLARITY_DATA_DIR", ROOT / "data"))   # same override as scripts/pull_tcgdex.py
CARDS = DATA / "cards.parquet"                  # one row per card; local_image_path is relative to DATA
IMAGES_DIR = DATA / "images"                    # reference images, {set_id}/{card_id}.webp

# --------------------------------------------------------------------------- search index
INDEX_DIR = DATA / "index"                      # made by python -m clarity.embedding.build_index
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"  # CLIP embeddings of every reference image
IDS_FILE = INDEX_DIR / "card_ids.parquet"       # card id for each row of the embeddings
FAISS_FILE = INDEX_DIR / "cards.faiss"          # inner-product index over the embeddings

# --------------------------------------------------------------------------- synthetic test set
SYNTH_DIR = DATA / "synthetic"                  # made by clarity.evaluation.synthetic.build_set()
SYNTH_SUBSET = SYNTH_DIR / "test_subset.csv"    # the cards chosen for the synthetic set
SYNTH_QUERIES = SYNTH_DIR / "queries.csv"       # one row per damaged image, with its corners
SYNTH_RESULTS = SYNTH_DIR / "results_perfect_crop.csv"   # written by notebooks/eval_synthetic.ipynb

# --------------------------------------------------------------------------- TCG-AR real test set
TCGAR_DIR = DATA / "external" / "tcgar_real"    # downloaded separately; see README.md
TCGAR_IMAGES = TCGAR_DIR / "images"             # the 51 photos (frames)
TCGAR_ANNOTATIONS = TCGAR_DIR / "annotations_identity"   # card corners and ids, one file per frame
TCGAR_ID_MAPPING = TCGAR_DIR / "id_mapping.csv"  # annotation ids mapped to TCGdex ids
TCGAR_CROPS = TCGAR_DIR / "crops"               # cards cut out by notebooks/eval_tcgar.ipynb
TCGAR_RESULTS = TCGAR_DIR / "results_baseline.csv"   # written by notebooks/eval_tcgar.ipynb

# --------------------------------------------------------------------------- model
CLIP_MODEL = "openai/clip-vit-large-patch14-336"   # CLIP ViT-L/14 at 336x336
CLIP_INPUT_SIZE = 336                           # images are squashed to 336x336, not center-cropped
EMBED_DIM = 768                                 # length of a CLIP image embedding
DEVICE = "cuda"                                 # CLIP runs on the GPU

# --------------------------------------------------------------------------- card images
CARD_W, CARD_H = 600, 825                       # size of TCGdex reference images and of crops
CARD_SIZE = (CARD_W, CARD_H)                    # the same, as a (width, height) tuple

# --------------------------------------------------------------------------- search and batching
TOP_K = 5                                       # matches shown to the user
EVAL_K = 10                                     # candidates kept for OCR verification and evaluation
BATCH_SIZE = 32                                 # images per embedding batch
SEED = 0                                        # random seed for samples and synthetic damage

# --------------------------------------------------------------------------- pipeline decisions
# Placeholders until calibrated on real photos.
MIN_SCORE = 0.55                                # below this top-1 score, the answer is "not_found"
CONFIDENT_MARGIN = 0.02                         # top-1 minus top-2 score needed for a confident visual match
OCR_STRIP_FRACTION = 0.25                       # bottom part of the card that OCR reads
