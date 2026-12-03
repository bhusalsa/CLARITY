# CLARITY

**C**ard **L**ocalization, **A**utomated **R**ecognition, and **I**mage-Driven **T**rading card **Y**ield

CLARITY identifies the exact Pokémon card in a photo: not only which Pokémon it is, but which printing, from which set. It compares the photo with 19,665 reference images from the TCGdex database and returns one confident answer, a short list of likely cards, or "not found". A small web app shows the answer and, in a "Behind the scenes" panel, every step the system took to reach it.

## How it works

`identify()` in `clarity/pipeline.py` runs four steps.

1. **Crop.** The cropper (`clarity/cropping/cropper.py`) looks for card-shaped regions in two ways: mid-gray regions (median blur, a 70-200 brightness mask, morphological closing) and outlines from edge detection (Canny). Every candidate that covers at least 0.5% of the photo and is taller than it is wide gets a score for how much it looks like a card: its height-to-width ratio compared with a real card (88 x 63 mm), how rectangular it is, how much of its bounding box it fills, and its size, with a penalty if it touches the photo's border. The best-scoring region is cut out as an upright box and resized to 600x825.
2. **Search.** Both the crop and the full photo are searched, each upright and turned 180 degrees, so a card photographed upside down is still found. Each image is embedded with CLIP ViT-L/14 at 336x336 pixels (the image is squashed to a square, not center-cropped, so the whole card is kept). The 768-dimensional embeddings are normalized, and a FAISS `IndexFlatIP` index finds the reference cards with the highest cosine similarity. The view with the best top-1 score is kept, together with its 10 nearest cards.
3. **OCR check.** EasyOCR reads the bottom 25% of the winning image at full resolution: the cropper's region cut from the original photo, or the whole photo if the full-photo view won. For each of the 10 candidates, the system looks for that card's collector number and set total in the text (for example `4/102`). A candidate counts as found only if the text contains its number and total with no other digit attached (see `clarity/ocr/README.md`). Found candidates move to the front.
4. **Decide.**
   - **not_found:** the best similarity score is below `MIN_SCORE` (0.55).
   - **match:** OCR found exactly one candidate's number, or OCR found none and CLIP's top-1 score leads its top-2 by at least `CONFIDENT_MARGIN` (0.02).
   - **candidates:** in every other case. If OCR found several candidates, those are shown; otherwise the five closest cards.

The thresholds are in `clarity/config.py`. They are placeholders that have not yet been calibrated on real photos.

### Web app

`app/backend/app.py` is a Flask server with one upload endpoint. `app/frontend/templates/index.html` is the page: upload a PNG, JPEG or WebP photo, and it shows the status, the reason and the matching cards. Below the answer, the **Behind the scenes** panel shows each step for that photo: the cropper's intermediate images and its scored candidates, every view searched (with the winner marked), CLIP's top matches and margin, the strip OCR read with the text it found, and the final decision with the time per step. Every image can be clicked to open it full size.

## Results

All numbers below are taken from saved notebook outputs or from `data/evaluation/end_to_end_summary.csv`. The test sets are described in [Test data](#test-data).

### Full system (photo in, final answer out)

From `notebooks/eval_end_to_end.ipynb` (saved outputs) and `data/evaluation/end_to_end_summary.csv`. Synthetic: 150 images per damage level, given to the system as they are. TCG-AR: 635 single-card photos cut from the TCG-AR images, each the labelled card's area enlarged by 50% on each side, so neighbouring cards are partly visible.

| Test set | Images | Top-1 | Shortlist | CLIP top-1 (before OCR) | Answered "match" | Precision of "match" |
|---|---|---|---|---|---|---|
| Synthetic, mild | 150 | 97.3% | 99.3% | 92.0% | 84.0% | 100.0% |
| Synthetic, medium | 150 | 87.3% | 98.7% | 87.3% | 64.7% | 99.0% |
| Synthetic, harsh | 150 | 80.7% | 96.0% | 80.7% | 53.3% | 98.8% |
| Synthetic, all | 450 | 88.4% | 98.0% | 86.7% | 67.3% | 99.3% |
| TCG-AR single cards | 635 | 12.3% | 17.5% | 12.3% | 11.8% | 53.3% |

- **Top-1:** the first card returned is the right one. **Shortlist:** the right card is anywhere in what the app shows. **Precision of "match":** of the answers given as one confident match, the share that were right.
- **OCR:** it found a candidate's number on 42.0% of the mild images and 2.0% of the medium images, and on none of the harsh or TCG-AR images. On the synthetic set it changed 8 answers from wrong to right and none from right to wrong.
- **Time per photo:** synthetic mean 680 ms (95th percentile 907 ms); TCG-AR mean 391 ms (95th percentile 474 ms).

**Ablations** (same notebook): top-1, with shortlist in brackets, with one part switched off. Synthetic medium: 150 images. TCG-AR: a sample of 200 of the single-card photos.

| | Synthetic medium | TCG-AR |
|---|---|---|
| Full system | 87.3% (98.7%) | 13.0% (19.5%) |
| No OCR | 87.3% (98.7%) | 13.0% (19.5%) |
| Cropper view only | 86.7% (98.0%) | 13.0% (19.0%) |
| Full-photo view only | 79.3% (96.7%) | 3.0% (8.5%) |
| No 180-degree turn | 80.0% (92.0%) | 7.0% (14.5%) |

The TCG-AR result shows the main weakness: when other cards are visible, the cropper often does not isolate the right one, and the search then matches a different card. The TCG-AR cards are also French, while the reference images are English.

### Search alone, with the card cut out from its known corners

From `notebooks/eval_synthetic.ipynb` (saved outputs). Synthetic set: 1,700 cards (100 from each of 17 series), each at three damage levels, 5,100 images in total. Each image is flattened using its stored corners and turned upright before search, so this measures the search step on its own.

| Level | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| Mild | 97.1% | 100.0% | 100.0% |
| Medium | 94.2% | 99.9% | 100.0% |
| Harsh | 88.3% | 99.1% | 99.6% |
| All | 93.2% | 99.7% | 99.9% |

### Search alone on TCG-AR (cards cut from hand-labelled corners)

From `notebooks/eval_tcgar.ipynb` (saved outputs). Each labelled card is warped flat from its four hand-labelled corners, turned upright using the dataset's orientation label, and searched; the cropper is not used. 635 annotations of 213 distinct cards, in 51 photos.

| | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| All annotations (n=635) | 57.5% | 82.4% | 89.6% |
| Distinct cards (n=213) | 60.9% | 84.8% | 90.0% |

For distinct cards, each card's accuracy is first averaged over all of its annotations and then averaged over the 213 cards, so a card that appears many times counts once.

Orientation matters: 203 of the annotations (88 distinct cards) show the card upside down. Turned upright using the label, their top-1 is 65.5% (top-5 87.2%); left upside down, it is 4.9% (top-5 13.3%).

### OCR upper bound

From `notebooks/eval_synthetic.ipynb` (saved outputs). These numbers assume the collector number is read perfectly and re-rank CLIP's top 10 by it. They are upper bounds, not results the system achieves.

| Top-1 | CLIP alone | Perfect number and set total | Perfect number only |
|---|---|---|---|
| Synthetic, all levels (5,100 images, cut from known corners) | 93.2% | 99.7% | 99.5% |
| TCG-AR (635 annotations, cut from hand-labelled corners) | 57.6% | 89.6% | 88.0% |

The TCG-AR row comes from an earlier run of `notebooks/eval_tcgar.ipynb`: `eval_synthetic.ipynb` read that run's results file and has not been rerun since. The current saved run of `eval_tcgar.ipynb` gives 57.5% for CLIP alone (see the table above).

## Setup

Requirements: Python 3.12 and an NVIDIA GPU with CUDA (CLIP runs on the GPU). The project was developed on Windows through WSL (Ubuntu).

```bash
git clone <repository-url>
cd CLARITY
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` points pip at the PyTorch CUDA 13.0 builds, so no separate PyTorch installation is needed. To check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Optionally, put a Hugging Face token in a `.env` file in the repository root (ignored by Git) to raise the download rate limit for the CLIP model:

```
HF_TOKEN=hf_...
```

### Card data and search index

All data lives in `data/`, which is not tracked by Git. Run these from the repository root.

```bash
python scripts/pull_tcgdex.py                       # card table and reference images
python scripts/pull_tcgdex.py --sets sv03.5         # or a single set, for testing
python -m clarity.embedding.build_index             # CLIP embeddings and the FAISS index
python -m clarity.embedding.build_index --reembed   # embed every card again
```

The pull can be stopped and restarted: a rerun skips what is already on disk and retries earlier failures. Use `--data-dir` or the `CLARITY_DATA_DIR` environment variable to store the data elsewhere.

### Synthetic test set

```bash
python -c "from clarity.evaluation.synthetic import build_set; build_set()"
```

This writes `data/synthetic/`. `notebooks/generate_test_images.ipynb` does the same and shows a sample; in its last saved run, building the set took 8 minutes 30 seconds.

### TCG-AR test set

The TCG-AR real test set comes from the TCG-AR paper ([arXiv:2607.02090](https://arxiv.org/abs/2607.02090)); its code is at [ULiege-VIULab/tcg-ar](https://github.com/ULiege-VIULab/tcg-ar).

1. Clone the TCG-AR repository and, inside it, run `python -m scripts.download_assets --only real --force` (`--force` is needed because the annotations are already part of the clone).
2. Copy the extracted `real/real/` folder to `data/external/tcgar_real/`.
3. Create `data/external/tcgar_real/id_mapping.csv`, which maps the dataset's Pokémon TCG API ids to TCGdex ids. It was made with a local notebook that is not part of the repository.

The images belong to the paper's authors and no data license is stated, so they are used for evaluation only.

## How to run

All commands run from the repository root with `.venv` active.

**Web app.** Loads the models, then serves the page at http://127.0.0.1:5000:

```bash
python -m app.backend.app
```

**Command line.** Identify one photo and print the answer, or the full result as JSON:

```bash
python -m clarity.pipeline data/images/base1/base1-4.webp
python -m clarity.pipeline data/images/base1/base1-4.webp --json
```

**From Python:**

```python
from clarity.pipeline import identify

result = identify("data/images/base1/base1-4.webp")   # a path, raw bytes or a PIL image
print(result["status"], result["reason"], result["matches"])
```

**Tests.** Tests that need the GPU and the index are skipped when either is missing:

```bash
python -m pytest tests/ -q
```

**Evaluation notebooks.** Open them in VS Code with the `.venv` kernel, started in the `notebooks/` folder (VS Code's default), and run all cells.

| Notebook | What it measures | What it saves |
|---|---|---|
| `eval_end_to_end.ipynb` | The full system on synthetic and TCG-AR single-card photos: accuracy, statuses, OCR, views, time, mistakes, ablations | `data/evaluation/end_to_end.csv`, `end_to_end_summary.csv` |
| `eval_synthetic.ipynb` | Search alone on the synthetic set cut from known corners, and the OCR upper bound | `data/synthetic/results_perfect_crop.csv` |
| `eval_tcgar.ipynb` | Search alone on TCG-AR cards cut from hand-labelled corners | `data/external/tcgar_real/crops/`, `results_baseline.csv`, `results_unrotated_flag2.csv` |
| `eval_ocr.ipynb` | Real OCR readings on both test sets, compared with the earlier number-reading approach | `results_ocr.csv` in `data/synthetic/` and `data/external/tcgar_real/` |
| `generate_test_images.ipynb` | Builds the synthetic test set | `data/synthetic/` |

`eval_tcgar.ipynb` must run before `eval_synthetic.ipynb` and `eval_ocr.ipynb`, which read its results.

## Test data

- **Reference images (TCGdex).** 19,665 English card images, one per card, at 600x825 pixels. These are what the search compares against.
- **Synthetic set.** Reference cards damaged at three levels (mild, medium, harsh): color changes, a possible 180-degree turn, a perspective tilt onto a random background, lower resolution with blur, and JPEG compression. 100 cards from each of 17 series. Made by `clarity/evaluation/synthetic.py`.
- **TCG-AR real photos.** 51 photos of real French cards on a table, with hand-labelled card corners. See [TCG-AR test set](#tcg-ar-test-set).
- **Own photos.** Planned. `eval_end_to_end.ipynb` evaluates them automatically once `data/test_photos/` holds photos and a `labels.csv` with the columns `filename` and `card_id`.

### Card data

`scripts/pull_tcgdex.py` downloads card metadata and images from the [TCGdex API](https://tcgdex.dev). It drops Pokémon TCG Pocket cards (digital only) and cards without an image, which leaves 19,666 cards from 17 physical series. One of them, `dc1-1`, has no image in any format, so the index holds 19,665 cards. `data/cards.parquet` has one row per card with its id, name, number (`localId`), set, series, official set size, rarity, illustrator and `local_image_path` (relative to `data/`).

```
data/
├── cards.parquet, cards.csv   card table
├── raw/                       raw TCGdex API responses
├── images/                    reference images, {set_id}/{card_id}.webp
├── index/                     embeddings.npy, card_ids.parquet, cards.faiss
├── synthetic/                 synthetic test images and results
├── external/tcgar_real/       TCG-AR images, annotations and results
└── evaluation/                end-to-end evaluation results
```

## Project structure

```
CLARITY/
├── clarity/        the Python package: config.py, pipeline.py and the parts below
│   ├── cropping/   finds the card in a photo
│   ├── embedding/  CLIP model, image embeddings, FAISS index and search
│   ├── ocr/        checks candidates against the collector number on the card
│   └── evaluation/ synthetic test set and end-to-end evaluation code
├── app/            Flask web app: backend/ (server) and frontend/ (page)
├── scripts/        pull_tcgdex.py downloads the card data
├── notebooks/      evaluations and experiments
├── tests/          pytest tests
├── test_photos/    naming and labelling rules for our own photos
├── archive/        early API test notebooks, kept for reference
└── data/           card data, index and test sets (not tracked by Git)
```

## Team

- **Samipya:** embedding, search, OCR, the pipeline and the evaluation.
- **Tiernan:** cropping and the web app.

## Data sources and references

- [TCGdex](https://tcgdex.dev): card metadata and reference images.
- TCG-AR dataset: [paper](https://arxiv.org/abs/2607.02090) and [code and data](https://github.com/ULiege-VIULab/tcg-ar).
- CLIP: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020)); model [`openai/clip-vit-large-patch14-336`](https://huggingface.co/openai/clip-vit-large-patch14-336) through [Hugging Face Transformers](https://github.com/huggingface/transformers).
- [FAISS](https://github.com/facebookresearch/faiss): similarity search.
- [EasyOCR](https://github.com/JaidedAI/EasyOCR): text recognition.
- [OpenCV](https://opencv.org): image processing in the cropper.
- [Flask](https://flask.palletsprojects.com): web app.

## Limitations and future work

- **Isolating one card among others.** When other cards are visible, the cropper often picks the wrong region; this is the main reason for the low TCG-AR accuracy.
- **Perspective warp.** The cropper cuts an upright box, so a tilted card keeps some background in the corners. Finding the card's four corners and warping it flat would give a cleaner image for both search and OCR.
- **Several cards per photo.** The system returns one answer per photo.
- **Thresholds.** `MIN_SCORE` and `CONFIDENT_MARGIN` have not been calibrated on real photos.
- **A held-out set of our own photos.** No real photos taken by the team have been evaluated yet.
- **Pricing and condition grading.** Planned extensions: estimating a card's price and grading its condition, for example its centering.

## Use of AI tools

We used an AI assistant (Claude) to help write and debug code, draft documentation, and plan experiments. We made the design decisions, reviewed and tested the code, ran every evaluation, and checked the reported results ourselves.
