# Project CLARITY

**C**ard **L**ocalization, **A**utomated **R**ecognition, and **I**mage-Driven **T**rading card **Y**ield

---

## 🧠 Overview

**CLARITY** identifies a Pokémon card from a photo. The cropping half finds the card and flattens it to an upright 600x825 image. The embedding half embeds that image with CLIP and searches a FAISS index of 19,665 reference card images from the TCGdex API, returning the closest matching cards. An OCR step reads the collector number printed on the card and uses it to re-rank CLIP's candidates.

**Later work:** price valuation (predicting card prices) and condition grading (for example, measuring card centering).

---

## 🚦 Current status

**Works now**

- Pulling card data and reference images from TCGdex (`scripts/pull_tcgdex.py`).
- Embedding images with CLIP ViT-L/14-336, building the FAISS index, and searching it (`clarity/embedding/`).
- Generating a synthetic test set from reference cards at three damage levels (`clarity/evaluation/synthetic.py`).
- Evaluating search on the synthetic set and on the TCG-AR real test set. Both evaluations crop the card from known corners, so they test search, not cropping.

**In progress**

- **Cropping (Tiernan):** `clarity/cropping/pipeline.py` is a prototype. It finds card outlines but doesn't warp or rotate the card yet, and it can't be imported yet (see `clarity/cropping/README.md`).
- **OCR re-ranking:** `clarity/ocr/read_number.py` reads the collector number and re-ranks candidates. So far only its upper bound has been measured, assuming a perfect reading (see Results). Accuracy with real OCR readings hasn't been measured yet.
- **End-to-end pipeline:** `identify()` in `clarity/pipeline.py` runs crop, search, OCR re-ranking and a final decision, and returns one match, a shortlist, or "not found". Its crop step is a placeholder until Tiernan's cropper is ready: it assumes the photo is already a cropped card and only resizes it. Its thresholds in `clarity/config.py` (`MIN_SCORE`, `CONFIDENT_MARGIN`, `MIN_OCR_CONFIDENCE`) are placeholders until calibrated on real photos.
- **Search output:** `search()` returns `rank`, `card_id`, `name`, `set` and `score`. `identify()` adds `image_path` to its matches, as agreed in the handoff, but `search()` itself doesn't return it yet.

**Planned**

- `app/`: a backend with one identify endpoint, and a web page to upload a photo.
- `test_photos/`: our own labelled photos.
- Price valuation and condition grading.

---

## 📊 Results so far

All results below crop the card from known corners. They measure search, not cropping.

### TCG-AR real test set

635 card views across 213 distinct cards, in 51 images. From `notebooks/eval_tcgar.ipynb` (saved outputs) and `data/external/tcgar_real/results_baseline.csv`.

| | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| Per card view (635) | 57.6% | 82.2% | 89.6% |
| Per distinct card (213) | 61.1% | 84.8% | 90.0% |
| TCG-AR paper, as reported | 85.1% | 96.2% | — |

The setups differ. The paper uses a trained model and its own crops, and has a slightly larger catalog. We use frozen CLIP, hand-labelled corners and 19,665 reference cards. The TCG-AR cards are **French**, and our references are English, which is a likely factor but not a proven cause. Upside-down cards must be rotated before search: for the 203 upside-down views, top-1 is 66.0% when rotated and 4.9% when not.

### Synthetic test set

1,700 cards (100 from each of 17 series) at three damage levels, 5,100 queries in total. From `data/synthetic/results_perfect_crop.csv`, made by `notebooks/eval_synthetic.ipynb`.

| Level | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| Mild | 97.1% | 100.0% | 100.0% |
| Medium | 94.2% | 99.9% | 100.0% |
| Harsh | 88.3% | 99.1% | 99.6% |
| All | 93.2% | 99.7% | 99.9% |

### OCR re-ranking: upper bounds

These are **upper bounds, not achieved results**. They assume the collector number is read perfectly, then re-rank CLIP's top 10 by it. From `notebooks/eval_synthetic.ipynb`.

| Top-1 | CLIP alone | Perfect number and set total | Perfect number only |
|---|---|---|---|
| Synthetic | 93.2% | 99.7% | 99.5% |
| TCG-AR | 57.6% | 89.6% | 88.0% |

On TCG-AR, 89.6% equals the top-10 accuracy, because re-ranking can only reorder the top 10.

---

## 🛠️ Setup

The project runs on Windows through WSL (Ubuntu) with Python 3.12 and an NVIDIA GPU. CLIP is loaded onto the GPU (`"cuda"`), so a GPU is required.

```bash
git clone <repository-url>
cd CLARITY

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` already points pip at the PyTorch CUDA 13.0 builds (`--extra-index-url https://download.pytorch.org/whl/cu130`), so no separate PyTorch install is needed. In WSL, the GPU driver comes from Windows. Check that the GPU is visible with:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

**Optional:** a Hugging Face token raises download rate limits for the CLIP model. Put it in a `.env` file at the repo root, which Git ignores:

```
HF_TOKEN=hf_...
```

In VS Code, select `.venv` as the notebook kernel. Leave the kernel starting in the notebook's own folder, which is VS Code's default: `eval_synthetic.ipynb` and `generate_test_images.ipynb` take the repo root to be the parent of the folder they start in.

---

## ▶️ Running each step

Run everything from the repo root with `.venv` active, in this order.

**1. Pull the card data and reference images** (about 35 minutes and 1.5 GB):

```bash
python scripts/pull_tcgdex.py                 # all cards
python scripts/pull_tcgdex.py --sets sv03.5   # a single set, for testing
```

**2. Build the search index:**

```bash
python -m clarity.embedding.build_index             # reuses saved embeddings if they match the catalog
python -m clarity.embedding.build_index --reembed   # embeds every card again
```

**3. Search for a card:**

```bash
python - <<'PY'
from clarity.embedding.encoder import embed_image
from clarity.embedding.search import search

for match in search(embed_image("data/images/base1/base1-4.webp"), k=5):
    print(match)
PY
```

Or run the whole pipeline on an image. It accepts a file path, raw bytes or a PIL image, and tries the card both ways up:

```bash
python - <<'PY'
from clarity.pipeline import identify

result = identify("data/images/base1/base1-4.webp")
print(result["status"], "-", result["reason"])
for match in result["matches"]:
    print(match)
PY
```

`status` is `"match"` (one confident answer), `"candidates"` (up to five closest matches) or `"not_found"`. The result also includes the OCR reading, whether the card was upside down, and the time per stage.

**4. Build the synthetic test set** (about 9 minutes, 2.7 GB):

```bash
python -c "from clarity.evaluation.synthetic import build_set; build_set()"
```

**5. Run the evaluations.** Open each notebook in VS Code and choose Run All, in this order:

1. `notebooks/eval_tcgar.ipynb` needs the TCG-AR set and `id_mapping.csv` (see [Test data](#-test-data)). It writes the crops and `results_baseline.csv`.
2. `notebooks/eval_synthetic.ipynb` needs the synthetic set, and the TCG-AR results from step 1 for its OCR upper bounds.

**Tests:**

```bash
python -m pytest tests/
```

---

## 📦 Data

Everything lives in `data/`, which is **not tracked by Git**. It holds about 5 GB in total. To get it, either recreate it with the steps above, or copy the `data/` folder from a teammate, for example through the team's shared Drive. The TCG-AR files have to be downloaded separately (see [Test data](#-test-data)).

```
data/
├── raw/                        # raw TCGdex API responses
├── images/{set_id}/{card_id}.webp   # 600x825 reference images (19,665 files, ~1.5 GB)
├── cards.parquet               # one row per card (use this one)
├── cards.csv                   # same table as CSV
├── failures.jsonl              # unresolved pull failures
├── index/                      # made by build_index (~116 MB)
│   ├── embeddings.npy          # CLIP embeddings, float32 [19665, 768]
│   ├── card_ids.parquet        # card id for each row of embeddings.npy
│   └── cards.faiss             # FAISS inner-product index
├── synthetic/                  # made by build_set (~2.7 GB)
│   ├── mild/, medium/, harsh/  # damaged images, one per card per level
│   ├── test_subset.csv         # the 1,700 cards used
│   ├── queries.csv             # one row per query, with the damage applied and the corners
│   └── results_perfect_crop.csv   # search results, from eval_synthetic.ipynb
└── external/tcgar_real/        # TCG-AR real test set (~612 MB)
    ├── images/                 # 51 images, 1920x1080
    ├── annotations_identity/   # card corners and Pokémon TCG API ids, one file per frame
    ├── id_mapping.csv          # those ids mapped to TCGdex ids
    ├── crops/, crops_unrotated/   # made by eval_tcgar.ipynb
    └── results_baseline.csv, results_unrotated_flag2.csv
```

### How the TCGdex pull works

Card metadata and reference images come from the [TCGdex API](https://tcgdex.dev) (`https://api.tcgdex.net/v2/en`).

The pull script can be stopped and restarted at any time. A rerun skips cards that are already pulled and images already on disk, and retries anything listed in `failures.jsonl`. It sends at most about 20 requests per second, using 8 worker threads with retries and backoff. You can set a different location with `CLARITY_DATA_DIR` or `--data-dir`.

```
data/raw/
├── series.json            # /series: the 21 series (id, name, logo)
├── sets.json              # /sets: 220 sets (id, name, logo, cardCount)
├── set_series_map.json    # set id -> series id, built from /series/{id}
├── cards_list.json        # /cards: 23,736 cards (id, localId, name, image)
├── cards_detail.jsonl     # /cards/{id}: one full raw response per line (19,666 lines, ~48 MB)
└── image_fallbacks.jsonl  # ids whose image was converted from PNG (see below)
```

### Which cards are included

| | Cards |
|---|---|
| Listed by `/cards` | 23,736 |
| Dropped: Pokémon TCG Pocket (`tcgp` series, digital-only) | 2,480 |
| Dropped: no image in the API | 1,590 |
| **Kept** | **19,666** |

The kept cards come from 17 physical series: `base` through `sv` and `me`. One of them has no image (see Known gaps), so the index holds 19,665 cards.

### `cards.parquet` columns

| Column | Description |
|---|---|
| `id`, `name`, `localId` | TCGdex card id (always `{set_id}-{localId}`), card name, number within the set |
| `set_id`, `set_name`, `series_id` | Set and series the card belongs to |
| `set_card_count_official` | Official card count of the set |
| `category`, `rarity`, `stage` | e.g. `Pokemon` / `Trainer` / `Energy`, `Common`, `Basic` |
| `variant_firstEdition`, `variant_holo`, `variant_normal`, `variant_reverse`, `variant_wPromo` | Variant flags from the API |
| `hp`, `types`, `dexId`, `illustrator` | `types` and `dexId` are lists |
| `image_url` | Source URL (`{image}/high.webp`) |
| `local_image_path` | Path relative to `data/`; empty if the card has no image |
| `image_source` | `webp`, or `png_fallback` if `high.webp` was missing and `high.png` was converted to webp |

Pricing, attacks and other fields that aren't in the slim table are still available in `raw/cards_detail.jsonl`.

### Known gaps

- `ex14-97` and `sv03.5-163` were saved through the PNG fallback.
- `dc1-1` (Team Magma's Numel, Double Crisis) has no image on TCGdex in any format. It is in the table with an empty `local_image_path`.

### Loading the data

```python
import pandas as pd
from pathlib import Path
from PIL import Image

cards = pd.read_parquet("data/cards.parquet")
card = cards[cards["local_image_path"].notna()].iloc[0]
Image.open(Path("data") / card["local_image_path"])
```

---

## 🧪 Test data

**Reference images (TCGdex).** The 19,665 English card images in `data/images/` are what search compares against. See [Data](#-data).

**TCG-AR real test set.** 51 images (1920x1080) of real cards with hand-labelled corners, from the TCG-AR paper ([arXiv:2607.02090](https://arxiv.org/abs/2607.02090), code at [ULiege-VIULab/tcg-ar](https://github.com/ULiege-VIULab/tcg-ar)). **The cards are French.** To get it:

1. Clone the TCG-AR repository and, from inside it, run:
   ```bash
   python -m scripts.download_assets --only real --force
   ```
   `--force` is needed because the annotations already ship with the clone.
2. Copy the extracted `real/real/` folder to `data/external/tcgar_real/`.
3. Map the card ids from the Pokémon TCG API scheme to TCGdex ids. This was done in `notebooks/test_tcgar_mapping.ipynb`, which writes `data/external/tcgar_real/id_mapping.csv`.

The images belong to the paper's authors, and no data license is stated, so we use them for evaluation only.

**Synthetic test set.** Made from our own reference images by `clarity/evaluation/synthetic.py`: 100 cards from each series, each damaged at three levels with color changes, a 180° flip, perspective tilt, lower resolution and blur, and JPEG compression.

**Our own photos.** Planned, in `test_photos/`. None have been added yet.

---

## 🗂️ Project structure

```
CLARITY/
├── clarity/                   # the Python package
│   ├── pipeline.py            # identify(): photo in -> match, shortlist or "not found"
│   ├── config.py              # shared paths, model settings and thresholds
│   ├── cropping/              # find the card in a photo -> upright 600x825 crop (prototype)
│   ├── embedding/             # CLIP model, encoder, FAISS index build, search
│   ├── ocr/                   # read the collector number, re-rank candidates
│   └── evaluation/            # synthetic test set generator
├── app/
│   ├── backend/               # planned: API with one "identify this card" endpoint
│   └── frontend/              # planned: web page to upload a photo
├── scripts/                   # pull_tcgdex.py downloads the card data
├── tests/                     # pytest tests
├── notebooks/                 # evaluations and experiments
├── test_photos/               # planned: our own labelled photos
├── archive/                   # early API test notebooks, kept for reference only
├── requirements.txt
└── data/                      # card data, images, index, test sets (not tracked by Git)
```

### Ownership

| Area | Owner |
|---|---|
| `clarity/embedding/`, `clarity/ocr/` | Samipya |
| `clarity/cropping/` | Tiernan |
| `clarity/evaluation/`, `app/`, `tests/`, `notebooks/`, `test_photos/` | Shared |
| `scripts/`, `data/` | Samipya |

The two halves meet at one handoff. Cropping outputs a single upright RGB image at 600x825, or "no card found". Search returns up to five ranked cards. See the READMEs in `clarity/cropping/` and `clarity/embedding/`.

---

## 🧰 Tech stack

- **Language:** Python 3.12
- **Embedding and search:** PyTorch, Hugging Face Transformers (CLIP), FAISS
- **Vision and OCR:** OpenCV, Pillow, EasyOCR
- **Data:** pandas, PyArrow
- **Planned:** FastAPI for the backend
