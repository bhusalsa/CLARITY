# clarity/evaluation/

Measures how well CLARITY works by running the full pipeline on the labelled photos in `test_photos/` and comparing the results with `labels.csv`. **Shared** by Samipya and Tiernan.

## Suggested files

| File | What it would do |
|---|---|
| `evaluate.py` | Report top-1 and top-5 accuracy (is the correct card first, or in the top five?) and the crop success rate (how often cropping finds a card). |
