# clarity/

The CLARITY Python package: everything between "photo in" and "matching cards out". It is split into `cropping/` (Tiernan), `embedding/` (Samipya) and `evaluation/` (shared); the files at this level are shared and tie the two halves together.

## Suggested files

| File | What it would do |
|---|---|
| `config.py` | One place for shared settings: data and index paths, CLIP model name, crop size (600x825), and top-k (5). |
| `pipeline.py` | End to end: run cropping on a photo, then search with the crop, and return the ranked matches or "no card found". |
