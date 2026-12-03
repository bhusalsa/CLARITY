# clarity/evaluation/

Test data and measurements for how well CLARITY works. **Owner: Samipya.** The evaluations themselves are notebooks in `notebooks/`; their results are summarized in the root README.

## `synthetic.py`

Builds the synthetic test set from the reference images.

- `pick_subset(per_series=100)` picks 100 random cards with an image from each series (seed 0) and saves `data/synthetic/test_subset.csv`.
- `degrade(card, level, rng)` damages a card at one of three levels, `mild`, `medium` or `harsh`: a color change (brightness, contrast, saturation), a 180-degree turn (never at mild, 10% of the time at medium, 50% at harsh), a perspective tilt onto a random-colored background, lower resolution with blur, and JPEG compression. `only=` applies a single kind of damage.
- `build_set()` damages every subset card at every level, saves the images to `data/synthetic/{level}/`, and writes `data/synthetic/queries.csv` with the settings and corners of each image. `load_queries()` reads it back.
- `flatten(img, corners)` undoes the tilt using the saved corners (a "perfect crop").

```bash
python -c "from clarity.evaluation.synthetic import build_set; build_set()"
```

## `end_to_end.py`

The full-system evaluation used by `notebooks/eval_end_to_end.ipynb`: photo in, `identify()`, final answer out.

- **Test sets:** `synthetic_set()` (synthetic images as they are, not flattened), `tcgar_set()` (each labelled TCG-AR card's area enlarged by 50% on each side) and `own_photos_set()` (`data/test_photos/labels.csv` with columns `filename` and `card_id`, skipped with a message if missing).
- **`run(rows, ablation)`** calls `identify()` on every image and records the answer, CLIP's top 10 before OCR, the OCR outcome, the winning view and the time per stage.
- **`system(ablation)`** switches one part off for an ablation, by temporarily replacing functions in `clarity.pipeline`: no OCR, cropper view only, full-photo view only, or no 180-degree turn. The pipeline code itself is not changed.
- **`summarize()`, `outcome_shares()`, `timing_table()`, `add_mistakes()`** compute the metrics: top-1, shortlist, statuses, precision of "match", OCR fixes and breaks, views, time, and the kind of each mistake.
