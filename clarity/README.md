# clarity/

The CLARITY Python package: everything between "photo in" and "answer out". Import it from the repository root, for example `from clarity.pipeline import identify`.

| Folder or file | Contents | Owner |
|---|---|---|
| `pipeline.py` | `identify()`: crop, search, OCR check and decision | Samipya |
| `config.py` | Shared paths, model settings and decision thresholds | Shared |
| `cropping/` | `find_card()`: finds the card in a photo | Tiernan |
| `embedding/` | CLIP model, image embeddings, FAISS index and search | Samipya |
| `ocr/` | `verify_candidates()`: checks candidates against the collector number | Samipya |
| `evaluation/` | Synthetic test set and end-to-end evaluation code | Samipya |

## `pipeline.py`

`identify(image, debug=False)` takes a file path, raw bytes (for example an upload) or a PIL image. Files and bytes are turned upright using their EXIF orientation. The steps are:

1. **Crop:** `crop_card()` runs the cropper. The full photo is always kept as a second view. The cropper's region is also cut from the original photo at full resolution, for OCR.
2. **Search:** `best_view()` embeds every view upright and turned 180 degrees, searches the index for the `EVAL_K` (10) nearest cards, and keeps the view with the best top-1 score.
3. **OCR check:** `verify_candidates()` reads the bottom of the winning image at full resolution, and `order_by_found()` moves the candidates whose number and set total were found to the front.
4. **Decide:** "not_found" if the best score is below `MIN_SCORE`; "match" if OCR found exactly one candidate, or if it found none and CLIP's top-1 leads its top-2 by at least `CONFIDENT_MARGIN`; otherwise "candidates".

It returns a dict:

| Key | Description |
|---|---|
| `status` | `"match"`, `"candidates"` or `"not_found"` |
| `reason` | Short explanation of the decision |
| `matches` | List of `{rank, card_id, name, set, score, image_path}`: one item for a match, up to `TOP_K` (5) for candidates, empty for not found. `image_path` is relative to `data/`. |
| `ocr` | `{"text", "outcome"}`: the cleaned OCR text and `"one candidate matched"`, `"several matched"` or `"no match"`; `None` if OCR did not run |
| `flipped` | Whether the winning view was turned 180 degrees |
| `timing_ms` | Milliseconds per stage: `crop`, `search`, `ocr`, `total` |
| `crop` | Which view won: `"cropper"` or `"full photo"` |

With `debug=True` the result also has a `debug` key with every intermediate image (as JPEG data URLs) and number, which the web app's "Behind the scenes" panel shows.

From the command line:

```bash
python -m clarity.pipeline data/images/base1/base1-4.webp
python -m clarity.pipeline data/images/base1/base1-4.webp --json
```

## `config.py`

Every path, model setting and threshold, with a one-line comment each. The decision thresholds are:

| Setting | Value | Meaning |
|---|---|---|
| `MIN_SCORE` | 0.55 | Below this top-1 similarity, the answer is "not_found" |
| `CONFIDENT_MARGIN` | 0.02 | Top-1 minus top-2 score needed for a confident visual match |
| `OCR_STRIP_FRACTION` | 0.25 | Bottom part of the card that OCR reads |
| `EVAL_K` | 10 | Candidates checked by OCR |
| `TOP_K` | 5 | Matches shown to the user |

`MIN_SCORE` and `CONFIDENT_MARGIN` are placeholders until calibrated on real photos. `DATA` can be moved with the `CLARITY_DATA_DIR` environment variable, as in `scripts/pull_tcgdex.py`.
