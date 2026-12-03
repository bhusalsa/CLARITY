# tests/

Automated tests. Run them from the repository root:

```bash
python -m pytest tests/ -q
```

`pytest.ini` in the repository root sets the import path and test folder, so a plain `pytest` works as well.

## Files

| File | What it tests |
|---|---|
| `test_data.py` | The card table from `scripts/pull_tcgdex.py` loads and its images open. Skipped if `data/` has not been pulled. |
| `test_pipeline.py` | `clarity/pipeline.py`, the cropper and the OCR check (see below). |

`test_pipeline.py` has three groups:

- **Decision logic:** search and OCR are replaced with fixed answers, so these tests run without a GPU, an index or data. They check every status `identify()` can return, the result keys, and the `debug=True` output.
- **Parts:** image loading (including EXIF orientation), the cropper on drawn test images (choosing the card over a table region, a gray patch, or when only edges show it), the full-resolution crop for OCR, the OCR strip, and the OCR number matching.
- **End to end:** the real model, index and OCR on reference cards, an upside-down card, a blank image and four TCG-AR crops. Skipped unless `data/index/` exists and a CUDA GPU is available.

## Possible additions

| File | What it would test |
|---|---|
| `test_app.py` | The Flask routes: an upload returns JSON, and wrong file types return 400. |
