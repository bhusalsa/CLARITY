# clarity/

The CLARITY Python package: everything between "photo in" and "matching cards out". Import it from the repo root, for example `from clarity.embedding.search import search`.

| Folder | What it does | Owner |
|---|---|---|
| `cropping/` | Find the card in a photo and produce an upright 600x825 crop (prototype) | Tiernan |
| `embedding/` | CLIP model, encoder, FAISS index build and search | Samipya |
| `ocr/` | Read the collector number and re-rank search candidates | Samipya |
| `evaluation/` | Synthetic test set generator | Shared |

## Files

| File | What it does |
|---|---|
| `config.py` | One place for shared settings: data, index, synthetic and TCG-AR paths, the CLIP model name and sizes, card size (600x825), top-k (5), batch size (32), seed (0), and the pipeline's decision thresholds. `DATA` can be moved with the `CLARITY_DATA_DIR` environment variable, as in `scripts/pull_tcgdex.py`. |
| `pipeline.py` | `identify(image)`: photo in, one card, a shortlist, or "not found" out. See below. |

## `pipeline.py`

`identify(image)` accepts a file path, raw bytes (for example an upload) or a PIL image, and runs these steps:

1. **Crop:** `crop_card()` is a placeholder until Tiernan's cropper is ready. It assumes the photo is already a cropped card and only resizes it to 600x825. A real cropper must return `(card image, None)`, or `(None, reason)` if no card is found.
2. **Search:** searches the card as given and turned 180°, keeps whichever orientation scores higher, and takes the top 10 candidates. If the best score is below `MIN_SCORE`, it returns "not found".
3. **OCR re-rank:** reads the collector number and moves candidates whose printed number matches to the front.
4. **Decide:**
   - **`match`, from OCR:** the number and set total match exactly one candidate, and the OCR confidence is at least `MIN_OCR_CONFIDENCE`.
   - **`match`, visual:** there's no OCR reading, and the top two scores differ by at least `CONFIDENT_MARGIN`.
   - **`candidates`:** in every other case, it returns the five closest matches.

It returns a dict:

| Key | Description |
|---|---|
| `status` | `"match"`, `"candidates"` or `"not_found"` |
| `reason` | Short explanation of the decision |
| `matches` | List of `{rank, card_id, name, set, score, image_path}`: one item for a match, up to five for candidates, empty for not found |
| `ocr` | What OCR read (number, total, confidence, raw text), or `None` |
| `flipped` | Whether the card was upside down |
| `timing_ms` | Time per stage: crop, search, OCR and total |

```python
from clarity.pipeline import identify

result = identify("data/images/base1/base1-4.webp")
```

The thresholds (`MIN_SCORE` 0.55, `CONFIDENT_MARGIN` 0.02, `MIN_OCR_CONFIDENCE` 0.5) are placeholders until calibrated on real photos. After OCR re-ranking, `matches` follow the re-ranked order, so scores aren't always in descending order.
