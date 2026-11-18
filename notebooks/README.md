# notebooks/

Jupyter notebooks for evaluations and experiments. **Shared** by Samipya and Tiernan. Anything that works and is needed again should move into `clarity/` as regular code.

Select `.venv` as the kernel, and leave the kernel starting in this folder (VS Code's default). `eval_synthetic.ipynb` and `generate_test_images.ipynb` take the repo root to be the parent of this folder.

## Tracked notebooks

| Notebook | What it does |
|---|---|
| `encoder.ipynb` | Early walkthrough of loading CLIP and embedding one card image step by step, with CLIP's default preprocessing. It uses an absolute path from one machine, and is superseded by `clarity/embedding/`. |
| `generate_test_images.ipynb` | Develops the synthetic damage functions step by step and builds the synthetic set. The final versions live in `clarity/evaluation/synthetic.py`. |
| `eval_tcgar.ipynb` | Evaluates search on the TCG-AR real test set: crops from the labelled corners, top-1/5/10, mistake types, score thresholds, accuracy by set, the upside-down experiment and a failure gallery. |
| `eval_synthetic.ipynb` | Evaluates search on the synthetic set with perfect crops: accuracy by level, mistake types, margin thresholds, and the OCR re-ranking upper bound on both test sets. Run `eval_tcgar.ipynb` first, because this notebook reads its results. |

## Scratch notebooks

Notebooks named `test_*.ipynb` are scratch work and are **not tracked by Git** (`.gitignore` excludes `/notebooks/test_*.ipynb`). They exist only on the machine that made them. Use this prefix for quick checks you don't need to share. Move anything worth keeping to a tracked notebook or to `clarity/`.

One scratch notebook produced a file the tracked notebooks need: `test_tcgar_mapping.ipynb` maps the TCG-AR card ids to TCGdex ids and writes `data/external/tcgar_real/id_mapping.csv`.

## Naming

Name notebooks by topic in snake_case, for example `eval_synthetic.ipynb`. Start evaluation notebooks with `eval_`. The early API test notebooks are kept separately in `archive/`.
