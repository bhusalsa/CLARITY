"""Check CLIP's candidates against the collector number printed on the card, using OCR.

The pipeline uses verify_candidates() and order_by_found(): OCR reads the bottom of the
card, and every candidate whose number and set total (for example "4/102") appear in the
text moves to the front. read_number(), parse_number() and rerank() are the earlier
approach (read one number, then compare); notebooks/eval_ocr.ipynb still uses them.
"""

import re
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
import torch

from clarity.config import CARDS, OCR_STRIP_FRACTION

# "4/102", "025/198", "SV107/SV122", "TG05/TG30". O, I and L are allowed in the digit
# part because OCR often reads 0 as O and 1 as I or L; they are fixed afterwards.
NUMBER_PATTERN = re.compile(r"([A-Z]{0,4})([0-9OIL]{1,3})\s*/\s*([A-Z]{0,4})([0-9OIL]{1,3})")
DIGIT_FIXES = str.maketrans({"O": "0", "I": "1", "L": "1"})


@lru_cache(maxsize=1)
def get_reader():
    """Load the OCR model once."""
    import easyocr
    return easyocr.Reader(["en"], gpu=torch.cuda.is_available())


@lru_cache(maxsize=1)
def load_cards():
    """The card table, indexed by id, for looking up each candidate's printed number."""
    return pd.read_parquet(CARDS).set_index("id")


def normalize_number(value):
    """'004' -> '4', 'tg05' -> 'TG5', so padded and unpadded forms compare equal."""
    s = str(value).strip().upper()
    prefix = s.rstrip("0123456789")
    digits = s[len(prefix):]
    return prefix + (str(int(digits)) if digits else "")


def printed_key(card_id):
    """(number, set total) as printed on the card, from the card table."""
    row = load_cards().loc[card_id]
    total = row["set_card_count_official"]
    return normalize_number(row["localId"]), (int(total) if pd.notna(total) else None)


def bottom_strip(card_image, fraction=OCR_STRIP_FRACTION, target_width=1800):
    """Return the bottom part of a card as a grayscale array, resized for OCR.

    `fraction` is the share of the card's height to keep (config.OCR_STRIP_FRACTION by
    default). The strip is resized to `target_width` pixels wide, keeping its proportions:
    enlarged with cubic interpolation or shrunk with area interpolation. For a 600-px-wide
    card this is a 3x enlargement.
    """
    arr = np.array(card_image.convert("RGB"))
    h, w = arr.shape[:2]
    strip = arr[int(h * (1 - fraction)):, :]
    scale = target_width / w
    size = (target_width, max(1, round(strip.shape[0] * scale)))
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    strip = cv2.resize(strip, size, interpolation=interpolation)
    return cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)


def parse_number(text):
    """Find a collector number in OCR text. Returns (number, total) or None."""
    match = NUMBER_PATTERN.search(text.upper())
    if not match:
        return None
    prefix, digits, _, total_digits = match.groups()
    number = prefix + digits.translate(DIGIT_FIXES)
    total = int(total_digits.translate(DIGIT_FIXES))
    return normalize_number(number), total


def read_number(card_image, min_confidence=0.3, fraction=0.10, target_width=1800):
    """Read one collector number from the bottom of a card (earlier approach).

    Returns a dict with number, total, confidence and the raw text, or None. Not used by
    the pipeline; kept for notebooks/eval_ocr.ipynb.
    """
    strip = bottom_strip(card_image, fraction, target_width)
    results = get_reader().readtext(strip)            # list of (box, text, confidence)
    results = [(text, conf) for _, text, conf in results if conf >= min_confidence]
    results.sort(key=lambda r: r[1], reverse=True)

    # Each piece of text on its own, most confident first
    for text, conf in results:
        parsed = parse_number(text)
        if parsed:
            return {"number": parsed[0], "total": parsed[1], "confidence": conf, "raw": text}

    # OCR sometimes splits "4/102" into "4" and "/102", so also try all text joined
    joined = " ".join(text for text, _ in results)
    parsed = parse_number(joined)
    if parsed:
        mean_conf = float(np.mean([c for _, c in results])) if results else 0.0
        return {"number": parsed[0], "total": parsed[1], "confidence": mean_conf, "raw": joined}
    return None


def rerank(candidates, reading):
    """Move candidates whose printed number matches a read_number() result to the front.

    Keeps CLIP's order within each group and returns (new order, outcome). Earlier
    approach, kept for notebooks/eval_ocr.ipynb.
    """
    if reading is None:
        return candidates, "no reading"

    keys = {c: printed_key(c) for c in candidates}

    full = [c for c in candidates if keys[c] == (reading["number"], reading["total"])]
    if full:
        rest = [c for c in candidates if c not in full]
        return full + rest, "matched number and total"

    by_number = [c for c in candidates if keys[c][0] == reading["number"]]
    if by_number:
        rest = [c for c in candidates if c not in by_number]
        return by_number + rest, "matched number only"

    return candidates, "no match"


# Characters OCR commonly produces in place of digits and of the slash
CONFUSIONS = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
                            "|": "1", "[": "1", "]": "1", "!": "1"})
SEPARATORS = "/1"          # a misread slash usually comes out as "1"


def ocr_texts(card_image, fraction=OCR_STRIP_FRACTION, target_width=1800):
    """All text OCR finds in the bottom strip, from a normal pass and a digits-only pass."""
    strip = bottom_strip(card_image, fraction, target_width)
    reader = get_reader()
    normal = [text for _, text, _ in reader.readtext(strip)]
    digits = [text for _, text, _ in reader.readtext(strip, allowlist="0123456789/")]
    return normal + digits


def clean(text):
    """Uppercase, fix common confusions, and remove spaces around a slash."""
    text = text.upper().translate(CONFUSIONS)
    return re.sub(r"\s*/\s*", "/", text)


def number_variants(card_id):
    """Return the strings a card's number and set total could appear as in cleaned OCR text.

    The number is used both as printed in localId (for example "035") and without leading
    zeros ("35"), followed by "/" or "1" (OCR often reads the slash as 1) and the set total,
    so 2/106 gives "2/106" and "21106". Cards with no known total use the number alone.
    """
    number, total = printed_key(card_id)
    raw = str(load_cards().loc[card_id, "localId"]).upper()
    numbers = {number, raw}                      # e.g. '35' and '035'
    if total is None:
        return {n for n in numbers}
    return {f"{n}{sep}{total}" for n in numbers for sep in SEPARATORS}


def verify_candidates(card_image, candidates):
    """Return the candidates whose number and set total appear on the card.

    OCR reads the bottom strip of `card_image` (see ocr_texts()). Each piece of text is
    cleaned and checked on its own against every candidate's number_variants(). A variant
    only counts if no digit touches it on either side, so "2/106" doesn't match inside
    "12/106" or "2/1060". Returns (found, text): the matching candidate ids in the order
    given, and the cleaned OCR pieces joined by " | ".
    """
    pieces = [clean(t) for t in ocr_texts(card_image)]

    def appears(variant):
        pattern = rf"(?<![0-9]){re.escape(variant)}(?![0-9])"
        return any(re.search(pattern, piece) for piece in pieces)

    found = [c for c in candidates if any(appears(v) for v in number_variants(c))]
    return found, " | ".join(pieces)


def order_by_found(candidates, found):
    """Move the OCR-verified candidates to the front, keeping CLIP's order in each group.

    Returns (new order, outcome), where outcome is "one candidate matched", "several
    matched" or "no match".
    """
    if not found:
        return candidates, "no match"
    rest = [c for c in candidates if c not in found]
    outcome = "one candidate matched" if len(found) == 1 else "several matched"
    return found + rest, outcome


def rerank_verified(card_image, candidates):
    """Run verify_candidates() and order_by_found() in one call. Returns (new order, outcome)."""
    found, _ = verify_candidates(card_image, candidates)
    return order_by_found(candidates, found)
