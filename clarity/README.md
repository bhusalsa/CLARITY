# clarity/

The CLARITY Python package: everything between "photo in" and "matching cards out". Import it from the repo root, for example `from clarity.embedding.search import search`.

| Folder | What it does | Owner |
|---|---|---|
| `cropping/` | Find the card in a photo and produce an upright 600x825 crop (prototype) | Tiernan |
| `embedding/` | CLIP model, encoder, FAISS index build and search | Samipya |
| `ocr/` | Read the collector number and re-rank search candidates | Samipya |
| `evaluation/` | Synthetic test set generator | Shared |

## Suggested files (not written yet)

| File | What it would do |
|---|---|
| `config.py` | One place for shared settings: data and index paths, CLIP model name, crop size (600x825), and top-k (5). |
| `pipeline.py` | End to end: run cropping on a photo, then search with the crop, and return the ranked matches or "no card found". |
