"""Shared settings for CLARITY: paths, model, sizes and search defaults, in one place.

Import from here instead of rebuilding paths in each module:

    from clarity.config import DATA, CARDS, FAISS_FILE, TOP_K
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------- repo
ROOT = Path(__file__).resolve().parents[1]      # clarity/config.py -> repo root
ENV_PATH = ROOT / ".env"                        # optional HF_TOKEN, ignored by Git

# --------------------------------------------------------------------------- data
# Same override as scripts/pull_tcgdex.py, so both agree on where the data lives.
DATA = Path(os.environ.get("CLARITY_DATA_DIR", ROOT / "data"))

CARDS = DATA / "cards.parquet"                  # one row per card (use this one)
CARDS_CSV = DATA / "cards.csv"
RAW_DIR = DATA / "raw"                          # raw TCGdex API responses
IMAGES_DIR = DATA / "images"                    # {set_id}/{card_id}.webp; local_image_path is relative to DATA

# Search index, made by `python -m clarity.embedding.build_index`
INDEX_DIR = DATA / "index"
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
IDS_FILE = INDEX_DIR / "card_ids.parquet"
FAISS_FILE = INDEX_DIR / "cards.faiss"

# Synthetic test set, made by clarity.evaluation.synthetic.build_set()
SYNTH_DIR = DATA / "synthetic"
SYNTH_SUBSET = SYNTH_DIR / "test_subset.csv"
SYNTH_QUERIES = SYNTH_DIR / "queries.csv"
SYNTH_RESULTS = SYNTH_DIR / "results_perfect_crop.csv"

# TCG-AR real test set (see the top-level README for how to get it)
TCGAR_DIR = DATA / "external" / "tcgar_real"
TCGAR_IMAGES = TCGAR_DIR / "images"
TCGAR_ANNOTATIONS = TCGAR_DIR / "annotations_identity"
TCGAR_ID_MAPPING = TCGAR_DIR / "id_mapping.csv"
TCGAR_CROPS = TCGAR_DIR / "crops"
TCGAR_RESULTS = TCGAR_DIR / "results_baseline.csv"

# --------------------------------------------------------------------------- model
CLIP_MODEL = "openai/clip-vit-large-patch14-336"
CLIP_INPUT_SIZE = 336                           # cards are squashed to 336x336, not center-cropped
EMBED_DIM = 768
DEVICE = "cuda"

# --------------------------------------------------------------------------- cards
CARD_W, CARD_H = 600, 825                       # size of TCGdex reference images and of crops
CARD_SIZE = (CARD_W, CARD_H)

# --------------------------------------------------------------------------- search and batching
TOP_K = 5                                       # matches shown to the user
EVAL_K = 10                                     # candidates kept in evaluations and for OCR re-ranking
BATCH_SIZE = 32                                 # images per embedding batch
SEED = 0                                        # random seed for subsets and synthetic damage

# --------------------------------------------------------------------------- pipeline decisions
# Placeholders until calibrated on real photos (TCG-AR scores run about 0.6-0.75)
MIN_SCORE = 0.55          # below this, the photo probably isn't a card in the catalog
CONFIDENT_MARGIN = 0.02   # top-1 minus top-2 score needed for a confident visual answer
MIN_OCR_CONFIDENCE = 0.5  # OCR readings below this aren't trusted to decide alone
OCR_STRIP_FRACTION = 0.25   # bottom part of the card that OCR reads