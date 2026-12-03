"""Synthetic test set: reference cards damaged at three levels (mild, medium, harsh).

Each image gets a color change, possibly a 180-degree flip, a perspective tilt onto a
random background, lower resolution with blur, and JPEG compression. build_set() saves
the images and queries.csv; load_queries() reads it back.
"""

import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from tqdm import tqdm

# CARD_W, CARD_H and DATA are also imported from here by notebooks/eval_synthetic.ipynb
from clarity.config import CARD_H, CARD_W, CARDS, DATA, SEED, SYNTH_DIR, SYNTH_QUERIES, SYNTH_SUBSET

LEVELS = {
    "mild":   {"corner_shift": 0.03, "max_angle": 3,  "flip_chance": 0.0,
               "color_range": (0.9, 1.1), "scale": 0.75, "blur": 0, "jpeg": 90},
    "medium": {"corner_shift": 0.08, "max_angle": 10, "flip_chance": 0.1,
               "color_range": (0.7, 1.3), "scale": 0.50, "blur": 1, "jpeg": 60},
    "harsh":  {"corner_shift": 0.15, "max_angle": 20, "flip_chance": 0.5,
               "color_range": (0.5, 1.5), "scale": 0.30, "blur": 3, "jpeg": 30},
}

KINDS = ["color", "flip", "perspective", "quality", "jpeg"]


def make_rng(*parts):
    """A repeatable generator for one card and level, e.g. make_rng(position, level_index)."""
    return np.random.default_rng([SEED, *parts])


def pick_subset(per_series=100):
    """Pick `per_series` random cards with an image from each series and save the list."""
    # load the cards that have images
    cards = pd.read_parquet(CARDS)
    has_image = cards["local_image_path"].notna() & (cards["local_image_path"] != "")
    cards = cards[has_image].reset_index(drop=True)

    # shuffle the table, then take the first per_series cards of each series
    sample = cards.sample(frac=1, random_state=SEED).groupby("series_id").head(per_series)

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SYNTH_SUBSET, index=False)

    return sample


def adjust_color(img, rng, low, high):
    """Change brightness, contrast and saturation by random factors between low and high."""
    # brightness
    b = float(rng.uniform(low, high))
    # contrast
    c = float(rng.uniform(low, high))
    # saturation
    s = float(rng.uniform(low, high))

    img = ImageEnhance.Brightness(img).enhance(b)
    img = ImageEnhance.Contrast(img).enhance(c)
    img = ImageEnhance.Color(img).enhance(s)

    return img, {"brightness": b, "contrast": c, "saturation": s}


def perspective(img, rng, corner_shift):
    """Place the card on a larger random-colored canvas with each corner moved randomly."""
    card = np.array(img)
    h, w = card.shape[:2]
    pad = int(w * 0.5)

    background = tuple(int(v) for v in rng.integers(0, 256, size=3))

    # Card corners in its own image: top-left, top-right, bottom-right, bottom-left
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])

    # Same corners on the bigger canvas, each nudged randomly
    dst = src + pad + rng.uniform(-corner_shift, corner_shift, size=(4, 2)) * w
    dst = dst.astype(np.float32)

    matrix = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(card, matrix, (w + 2 * pad, h + 2 * pad),
                              borderValue=background)
    return Image.fromarray(out), {"corners": np.round(dst, 1).tolist(), "background": list(background)}


def flatten(img, corners, size=(CARD_W, CARD_H)):
    """Undo the tilt using the saved corners."""
    w, h = size
    src = np.float32(corners)
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return Image.fromarray(cv2.warpPerspective(np.array(img), matrix, (w, h)))


def tilt(img, rng, max_angle):
    """Rotate the card by a random angle on a plain background."""
    angle = float(rng.uniform(-max_angle, max_angle))
    background = tuple(int(v) for v in rng.integers(0, 256, size=3))
    tilted = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=background)
    return tilted, {"angle": angle, "background": list(background)}


def untilt(img, angle, size=(CARD_W, CARD_H)):
    """Undo the tilt: rotate back, then cut the card out of the center."""
    straight = img.rotate(-angle, resample=Image.BICUBIC, expand=True)
    w, h = size
    left = (straight.width - w) // 2
    top = (straight.height - h) // 2
    return straight.crop((left, top, left + w, top + h))


def lower_quality(img, scale, blur):
    """Shrink and enlarge back (loses detail), then optionally blur."""
    arr = np.array(img)
    h, w = arr.shape[:2]
    small = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if blur > 0:
        k = 2 * blur + 1                                  # kernel size must be odd
        arr = cv2.GaussianBlur(arr, (k, k), 0)
    return Image.fromarray(arr), {"scale": scale, "blur": blur}


def compress_jpeg(img, quality):
    """Save as JPEG at the given quality and load it back."""
    arr = np.array(img)[:, :, ::-1]                       # RGB -> BGR for OpenCV
    _, encoded = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    arr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1]   # back to RGB
    return Image.fromarray(arr), {"jpeg_quality": quality}


def degrade(card_img, level, rng, only=None):
    """Apply the damage for one level. `only` applies a single kind, for ablations."""
    if only is not None and only not in KINDS:
        raise ValueError(f"only must be one of {KINDS} or None, got {only!r}")

    settings = LEVELS[level]
    record = {"level": level, "only": only}
    use = lambda kind: only is None or only == kind

    img = card_img

    if use("color"):
        low, high = settings["color_range"]
        img, values = adjust_color(img, rng, low, high)
        record.update(values)

    flipped = use("flip") and bool(rng.random() < settings["flip_chance"])
    if flipped:
        img = img.rotate(180)
    record["flipped"] = flipped

    shift = settings["corner_shift"] if use("perspective") else 0.0
    img, values = perspective(img, rng, shift)            # shift 0 = straight card on a canvas
    record.update(values)

    if use("quality"):
        img, values = lower_quality(img, settings["scale"], settings["blur"])
        record.update(values)

    if use("jpeg"):
        img, values = compress_jpeg(img, settings["jpeg"])
        record.update(values)

    return img, record


def build_set(levels=("mild", "medium", "harsh"), limit=None):
    """Damage every subset card at every level, save the images, and save queries.csv.

    `limit` builds only the first N cards, for a trial run.
    """
    subset = pick_subset()
    if limit is not None:
        subset = subset.head(limit)

    for level in levels:
        (SYNTH_DIR / level).mkdir(parents=True, exist_ok=True)

    rows = []
    for position, card in enumerate(tqdm(subset.itertuples(index=False), total=len(subset))):
        original = Image.open(DATA / card.local_image_path).convert("RGB")

        for level_index, level in enumerate(levels):
            img, record = degrade(original, level, make_rng(position, level_index))

            out_path = SYNTH_DIR / level / f"{card.id}.png"
            img.save(out_path)

            row = {
                "card_id": card.id,
                "image_path": str(out_path.relative_to(DATA)),
                **record,
            }
            row["corners"] = json.dumps(row["corners"])          # list -> text for the CSV
            row["background"] = json.dumps(row["background"])
            rows.append(row)

    queries = pd.DataFrame(rows)
    queries.to_csv(SYNTH_QUERIES, index=False)
    print(f"Saved {len(queries)} queries to {SYNTH_QUERIES}")
    return queries


def load_queries():
    """Read queries.csv back, turning the corner and background text into lists again."""
    queries = pd.read_csv(SYNTH_QUERIES)
    queries["corners"] = queries["corners"].apply(json.loads)
    queries["background"] = queries["background"].apply(json.loads)
    return queries
