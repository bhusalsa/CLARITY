# notebooks/

Evaluations and experiments. Code that is needed again belongs in `clarity/`; the notebooks import it from there.

Open them in VS Code with the `.venv` kernel and let the kernel start in this folder (VS Code's default). Several notebooks find the repository root from the folder they start in.

## Notebooks in the repository

| Notebook | What it measures or does | What it saves |
|---|---|---|
| `eval_end_to_end.ipynb` | The full system, photo in and final answer out, on synthetic images and TCG-AR single-card photos: top-1, shortlist, statuses, OCR, views, time, mistakes and ablations. Its last cell lists the key numbers. Runs in about 20 minutes. | `data/evaluation/end_to_end.csv`, `data/evaluation/end_to_end_summary.csv` |
| `eval_synthetic.ipynb` | Search alone on the synthetic set, with each image cut from its known corners, and the upper bound of OCR re-ranking with a perfect reading | `data/synthetic/results_perfect_crop.csv` |
| `eval_tcgar.ipynb` | Search alone on the TCG-AR cards, cut from their hand-labelled corners | `data/external/tcgar_real/crops/`, `crops_unrotated/`, `results_baseline.csv`, `results_unrotated_flag2.csv` |
| `eval_ocr.ipynb` | Real OCR readings on both test sets, compared with the earlier number-reading approach | `results_ocr.csv` in `data/synthetic/` and `data/external/tcgar_real/` |
| `generate_test_images.ipynb` | Builds the synthetic test set with the functions in `clarity/evaluation/synthetic.py`. The last cell rebuilds all of `data/synthetic/`. | `data/synthetic/` |
| `encoder.ipynb` | An early walkthrough of loading CLIP and embedding one card image | nothing |

Run `eval_tcgar.ipynb` before `eval_synthetic.ipynb` and `eval_ocr.ipynb`, which read its results. `eval_tcgar.ipynb` needs `data/external/tcgar_real/id_mapping.csv` (see the root README).

## Scratch notebooks

Notebooks named `test_*.ipynb` are not tracked by Git (`.gitignore` excludes `/notebooks/test_*.ipynb`). Use that prefix for quick checks that don't need to be shared, and move anything worth keeping into a tracked notebook or into `clarity/`.

## Naming

Use snake_case, and start evaluation notebooks with `eval_`. The early API test notebooks are in `archive/`.
