"""End-to-end evaluation: photo in, clarity.pipeline.identify, final answer out.

Builds the test sets, runs identify on each image (optionally with a part of the system
switched off by monkeypatching, never by changing pipeline code), and summarises the results.
Used by notebooks/eval_end_to_end.ipynb.
"""

import io
import time
from contextlib import contextmanager, redirect_stdout

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import clarity.pipeline as pipeline
from clarity.config import CARDS, DATA, SEED, TCGAR_ID_MAPPING, TCGAR_IMAGES
from clarity.evaluation.synthetic import load_queries

LEVELS = ("mild", "medium", "harsh")
OWN_PHOTOS = DATA / "test_photos"
ABLATIONS = ("full system", "no OCR", "cropper only", "full photo only", "no 180° flip")


def load_cards():
    """The card table, indexed by id (name, set_name, illustrator, local_image_path, ...)."""
    return pd.read_parquet(CARDS).set_index("id")


# --------------------------------------------------------------------------- test sets
# Each test set is a list of rows: {"test_set", "subset", "true_id", "path" or "frame"+"box", ...}

def synthetic_set(per_level=150, levels=LEVELS, seed=SEED):
    """Synthetic query images as they are (not flattened), `per_level` per damage level."""
    queries = load_queries()
    rows = []
    for level in levels:
        part = queries[queries["level"] == level]
        part = part.sample(min(per_level, len(part)), random_state=seed)
        for q in part.itertuples():
            rows.append({"test_set": "synthetic", "subset": level, "true_id": q.card_id,
                         "path": str(DATA / q.image_path), "flipped_truth": bool(q.flipped)})
    return rows


def tcgar_set(enlarge=0.5, sample=None, seed=SEED):
    """One image per labelled TCG-AR card: its bounding box grown by `enlarge` of its size on
    each side, clipped to the frame, so it looks like a photo of one card with background."""
    mapping = pd.read_csv(TCGAR_ID_MAPPING)
    mapping = mapping[mapping["status"] == "ok"]
    if sample is not None:
        mapping = mapping.sample(min(sample, len(mapping)), random_state=seed)
    rows = []
    for r in mapping.itertuples():
        xs, ys = (r.x1, r.x2, r.x3, r.x4), (r.y1, r.y2, r.y3, r.y4)
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        dx, dy = (x1 - x0) * enlarge, (y1 - y0) * enlarge
        rows.append({"test_set": "TCG-AR", "subset": "TCG-AR", "true_id": r.tcgdex_id,
                     "frame": int(r.frame), "line": int(r.line), "upside_down": bool(r.flag2),
                     "box": (x0 - dx, y0 - dy, x1 + dx, y1 + dy)})
    return rows


def own_photos_set(folder=OWN_PHOTOS):
    """Your own photos: folder/labels.csv with columns filename, card_id. Returns (rows, message)."""
    labels = folder / "labels.csv"
    if not labels.exists():
        return [], (f"No own photos: {labels.relative_to(DATA.parent)} doesn't exist. "
                    "Add photos to data/test_photos/ and a labels.csv with columns filename,card_id.")
    table = pd.read_csv(labels)
    rows = [{"test_set": "own photos", "subset": "own photos", "true_id": r.card_id,
             "path": str(folder / r.filename)} for r in table.itertuples() if (folder / r.filename).exists()]
    missing = len(table) - len(rows)
    return rows, f"{len(rows)} own photos" + (f" ({missing} listed files not found)" if missing else "")


def load_input(row):
    """The photo identify receives: a file path, or a TCG-AR frame region as a PIL image.
    Works on test-set rows and on rows of the results table."""
    if isinstance(row.get("path"), str):
        return row["path"]
    frame = Image.open(TCGAR_IMAGES / f"{int(row['frame'])}.png").convert("RGB")   # int: a results table stores it as float
    x0, y0, x1, y1 = row["box"]
    return frame.crop((max(0, round(x0)), max(0, round(y0)),
                       min(frame.width, round(x1)), min(frame.height, round(y1))))


# --------------------------------------------------------------------------- ablations

@contextmanager
def system(ablation="full system", capture=None):
    """Run identify with one part switched off, by monkeypatching best_view / verify_candidates.

    capture, if given, is a dict that receives CLIP's top-10 ids of the winning view (before
    OCR re-ranks them) on every call.
    """
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation {ablation!r}; choose from {ABLATIONS}")
    original_view, original_verify = pipeline.best_view, pipeline.verify_candidates

    def best_view(views, return_all=False):
        keep = {"cropper only": "cropper", "full photo only": "full photo"}.get(ablation)
        if keep:
            chosen = [v for v in views if v[0] == keep]
            views = chosen or views          # cropper found nothing: only the full photo exists
        *_, searched = original_view(views, return_all=True)
        options = [s for s in searched if not s[2]] if ablation == "no 180° flip" else searched
        best = max(options, key=lambda s: s[1][0]["score"])     # first of equal scores, as in best_view
        if capture is not None:
            capture["clip_ids"] = [r["card_id"] for r in best[1]]
        return (*best, searched) if return_all else best

    pipeline.best_view = best_view
    if ablation == "no OCR":
        pipeline.verify_candidates = lambda image, ids: ([], "")
    try:
        yield
    finally:
        pipeline.best_view, pipeline.verify_candidates = original_view, original_verify


def run(rows, ablation="full system", desc=None):
    """Run identify on every row and return one result row per image."""
    out = []
    with system(ablation, capture := {}) as _:
        for row in tqdm(rows, desc=desc or ablation, mininterval=30):
            capture.clear()
            start = time.perf_counter()
            with redirect_stdout(io.StringIO()):          # hide the cropper's "No card detected." prints
                result = pipeline.identify(load_input(row))
            wall = (time.perf_counter() - start) * 1000
            ids = [m["card_id"] for m in result["matches"]]
            clip_ids = capture.get("clip_ids", [])
            t = result["timing_ms"]
            out.append({
                **row,
                "ablation": ablation,
                "status": result["status"],
                "top1": ids[0] if ids else None,
                "returned_ids": "|".join(ids),
                "clip_top1": clip_ids[0] if clip_ids else None,
                "clip_top10": "|".join(clip_ids),
                "ocr_outcome": result["ocr"]["outcome"] if result["ocr"] else "not run",
                "view": result["crop"],
                "flipped": bool(result["flipped"]),
                "ms_crop": t.get("crop"), "ms_search": t.get("search"), "ms_ocr": t.get("ocr"),
                "ms_total": t.get("total", wall),
            })
    df = pd.DataFrame(out)
    df["correct"] = df["top1"] == df["true_id"]
    df["in_shortlist"] = [t in r.split("|") for t, r in zip(df["true_id"], df["returned_ids"])]
    df["clip_correct"] = df["clip_top1"] == df["true_id"]
    return df


# --------------------------------------------------------------------------- metrics

def mistake_type(true_id, pred_id, cards):
    """Why a wrong top-1 was wrong: a reprint (same name and illustrator), same name only,
    a different card, or no answer at all."""
    if pred_id is None or pd.isna(pred_id):
        return "no answer"
    t, p = cards.loc[true_id], cards.loc[pred_id]
    if t["name"] != p["name"]:
        return "different card"
    if pd.notna(t["illustrator"]) and t["illustrator"] == p["illustrator"]:
        return "same name and illustrator (reprint)"
    return "same name only"


def add_mistakes(df, cards):
    df = df.copy()
    df["mistake"] = [None if c else mistake_type(t, p, cards)
                     for c, t, p in zip(df["correct"], df["true_id"], df["top1"])]
    return df


def summarize(df, by="subset"):
    """One row of metrics per group (in percent where it's a share)."""
    def metrics(g):
        match = g["status"] == "match"
        wrong = ~g["correct"]
        row = {
            "images": len(g),
            "top-1 %": 100 * g["correct"].mean(),
            "shortlist %": 100 * g["in_shortlist"].mean(),
            "CLIP top-1 %": 100 * g["clip_correct"].mean(),
            "match %": 100 * match.mean(),
            "candidates %": 100 * (g["status"] == "candidates").mean(),
            "not found %": 100 * (g["status"] == "not_found").mean(),
            "precision of match %": 100 * g.loc[match, "correct"].mean() if match.any() else np.nan,
            "wrong given as match %": 100 * (wrong & match).sum() / wrong.sum() if wrong.any() else np.nan,
            "OCR fixed": int((~g["clip_correct"] & g["correct"]).sum()),
            "OCR broke": int((g["clip_correct"] & ~g["correct"]).sum()),
            "cropper view won %": 100 * (g["view"] == "cropper").mean(),
            "flipped %": 100 * g["flipped"].mean(),
            "ms total mean": g["ms_total"].mean(),
            "ms total p95": g["ms_total"].quantile(0.95),
        }
        return pd.Series(row)
    return df.groupby(by, sort=False).apply(metrics)


def outcome_shares(df, column, by="subset"):
    """Percentage of each value of `column` per group."""
    return (pd.crosstab(df[by], df[column], normalize="index") * 100).round(1)


def timing_table(df, by="test_set"):
    """Mean and 95th percentile time per stage, in ms."""
    stages = ["ms_crop", "ms_search", "ms_ocr", "ms_total"]
    g = df.groupby(by, sort=False)[stages]
    table = pd.concat({"mean": g.mean(), "p95": g.quantile(0.95)}, axis=1)
    return table.round(0)
