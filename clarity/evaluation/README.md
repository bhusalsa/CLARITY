# clarity/evaluation/

Test data and measurements for how well CLARITY works. **Shared** by Samipya and Tiernan.

## Files

| File | What it does |
|---|---|
| `synthetic.py` | Builds the synthetic test set from reference images. See below. |

### `synthetic.py`

- `pick_subset(per_series=100)` picks 100 random cards from each series (seed 0) and saves `data/synthetic/test_subset.csv`.
- `degrade(card, level, rng)` applies damage at one of three levels: `mild`, `medium` or `harsh`. The damage is a color change (brightness, contrast, saturation), a 180° flip (none at mild, 10% at medium, 50% at harsh), a perspective tilt onto a random background, lower resolution with blur, and JPEG compression. `only=` applies a single kind of damage, for ablations.
- `build_set()` damages every subset card at every level, saves the images to `data/synthetic/{level}/`, and writes `data/synthetic/queries.csv` with the settings and corners of each query.
- `load_queries()` reads `queries.csv` back.
- `flatten(img, corners)` undoes the tilt using the saved corners, giving the "perfect crop" used in the evaluation.

```bash
python -c "from clarity.evaluation.synthetic import build_set; build_set()"
```

The evaluations themselves are notebooks: `notebooks/eval_synthetic.ipynb` and `notebooks/eval_tcgar.ipynb`. Results are in the top-level README.

## Suggested files (not written yet)

| File | What it would do |
|---|---|
| `evaluate.py` | Run the full pipeline on the labelled photos in `test_photos/` and report top-1 and top-5 accuracy and the crop success rate (how often cropping finds a card). |
