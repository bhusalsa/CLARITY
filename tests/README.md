# tests/

Automated tests, run from the repo root with `python -m pytest tests/`. **Shared**: each owner writes the tests for their half, and both maintain the end-to-end test.

## Files

| File | What it does |
|---|---|
| `test_data.py` | Checks that the data pulled by `scripts/pull_tcgdex.py` loads correctly. Needs `data/` to exist. |
| `test_pipeline.py` | Tests `identify()` in `clarity/pipeline.py`. The decision tests replace search and OCR with fixed results, so they run anywhere and cover every status: not found, an OCR match, a visual match and a shortlist. The end-to-end tests run the real model on reference cards, an upside-down card, a blank image and four TCG-AR crops. They're skipped without `data/index/` and a CUDA GPU. |

## Suggested files (not written yet)

| File | What it would do |
|---|---|
| `test_cropping.py` | Test the cropping half: the output is 600x825 RGB and upright, and a photo with no card returns "no card found". |
| `test_embedding.py` | Test the embedding half: a reference card image finds itself as the top match, and results have the agreed fields. |

Embedding checks currently live in scratch notebooks (see `notebooks/README.md`), not in `tests/`.
