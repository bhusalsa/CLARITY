# Project CLARITY

**C**ard **L**ocalization, **A**utomated **R**ecognition, and **I**mage-Driven **T**rading card **Y**ield

---

## 🧠 Overview

**CLARITY** identifies Pokémon cards from photos. A user uploads a photo; the cropping half finds the card, flattens it to a clean, upright 600x825 image, and hands it to the embedding half, which embeds it with CLIP and searches a FAISS index of reference card images pulled from the TCGdex API, returning the five closest matching cards. A small backend and web page wrap this end to end, and a labelled set of real test photos measures how well it works.

**Future work:** condition assessment (measuring card centering) and market valuation (predicting card prices).

---

## 🗂️ Project Structure

```
CLARITY/
├── clarity/               # the Python package: everything between photo in and match out
│   ├── cropping/          # find the card in a photo and produce an upright 600x825 crop
│   ├── embedding/         # embed card images, build the FAISS index, search for matches
│   └── evaluation/        # measure top-1 / top-5 accuracy and crop success rate
├── app/
│   ├── backend/           # API server exposing one "identify this card" endpoint
│   └── frontend/          # web page to upload a photo and show the top five matches
├── scripts/               # one-off command-line tools (pull_tcgdex.py downloads the data)
├── tests/                 # automated tests for each half and the full pipeline
├── notebooks/             # experiments and exploration
├── test_photos/           # real photos of cards with labels.csv recording the right answer
├── archive/               # early API test notebooks, kept for reference only
└── data/                  # downloaded card data and images (not tracked by Git)
```

---

## 👥 Ownership

| Area | Owner |
|---|---|
| `clarity/embedding/` | Samipya |
| `clarity/cropping/` | Tiernan |
| `clarity/evaluation/`, `app/`, `tests/`, `notebooks/`, `test_photos/` | Shared |
| `scripts/`, `data/` | Samipya (already built) |

The two halves meet at one handoff: cropping outputs a single upright RGB image at 600x825 (or "no card found"), and search returns up to five ranked cards with card id, name, set, similarity score, and image path. See the READMEs in `clarity/cropping/` and `clarity/embedding/`.

---

## Tech Stack

* **Language:** Python
* **ML & Vision:** PyTorch, Hugging Face CLIP, OpenCV, FAISS, Scikit-Learn / XGBoost
* **Backend:** FastAPI

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/your-username/CLARITY.git
cd CLARITY

# Install dependencies
pip install -r requirements.txt

```

---

## 📦 Data

Card metadata and reference images come from the [TCGdex API](https://tcgdex.dev) (`https://api.tcgdex.net/v2/en`). Everything lives in `data/`, which is **not tracked by Git**. Run the pull script to create it:

```bash
python scripts/pull_tcgdex.py                 # all cards (~35 min, ~1.5 GB)
python scripts/pull_tcgdex.py --sets sv03.5   # a single set, for testing
```

The script can be stopped and restarted at any time. A rerun skips cards that are already pulled and images already on disk, and retries anything listed in `failures.jsonl`. It sends at most about 20 requests per second, using 8 worker threads with retries and backoff. You can set a different location with `CLARITY_DATA_DIR` or `--data-dir`.

### Layout

```
data/
├── raw/
│   ├── series.json            # /series: the 21 series (id, name, logo)
│   ├── sets.json              # /sets: 220 sets (id, name, logo, cardCount)
│   ├── set_series_map.json    # set id -> series id, built from /series/{id}
│   ├── cards_list.json        # /cards: 23,736 cards (id, localId, name, image)
│   ├── cards_detail.jsonl     # /cards/{id}: one full raw response per line (19,666 lines, ~48 MB)
│   └── image_fallbacks.jsonl  # ids whose image was converted from PNG (see below)
├── images/{set_id}/{card_id}.webp   # 600x825 card images (19,665 files, ~1.5 GB)
├── cards.parquet              # slim one-row-per-card table (use this one)
├── cards.csv                  # same table as CSV; list columns joined with "|"
└── failures.jsonl             # unresolved failures: id, stage, error
```

### Which cards are included

| | Cards |
|---|---|
| Listed by `/cards` | 23,736 |
| Dropped: Pokémon TCG Pocket (`tcgp` series, digital-only) | 2,480 |
| Dropped: no image in the API | 1,590 |
| **Kept** | **19,666** |

The kept cards come from 17 physical series: `base` through `sv` and `me`.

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

*(Note: This is an initial project overview and outline. Additional documentation, code modules, and training scripts will be added as development progresses.)*
