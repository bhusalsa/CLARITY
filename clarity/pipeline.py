"""End-to-end card identification: photo in, one card, a shortlist, or "not found" out."""

import io
import time

from PIL import Image

from clarity.config import (
    CARD_SIZE, CONFIDENT_MARGIN, EVAL_K, MIN_OCR_CONFIDENCE, MIN_SCORE, TOP_K,
)
from clarity.embedding.encoder import embed_pil_images
from clarity.embedding.search import load_index, search
from clarity.ocr.read_number import printed_key, read_number, rerank


def load_image(image):
    """Accept a file path, raw bytes (e.g. an upload), or a PIL image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    return Image.open(image).convert("RGB")


def crop_card(photo):
    """Placeholder until Tiernan's cropper is ready.

    Must return (card image of CARD_SIZE, None) or (None, reason). For now it assumes
    the photo is already a cropped card and only resizes it.
    """
    return photo.resize(CARD_SIZE), None


def best_orientation(card):
    """Search the card as given and turned 180 degrees; keep whichever matches better."""
    turned = card.rotate(180)
    embeddings = embed_pil_images([card, turned]).cpu().numpy().astype("float32")
    upright = search(embeddings[0], k=EVAL_K)
    flipped = search(embeddings[1], k=EVAL_K)
    if flipped[0]["score"] > upright[0]["score"]:
        return turned, flipped, True
    return card, upright, False


def add_image_paths(results):
    """Add each card's reference image path, as agreed in the search handoff."""
    _, _, cards = load_index()
    for r in results:
        r["image_path"] = str(cards.loc[r["card_id"], "local_image_path"])
    return results


def _result(status, reason, matches, reading, flipped, timing):
    return {"status": status, "reason": reason, "matches": matches,
            "ocr": reading, "flipped": flipped, "timing_ms": timing}


def identify(image):
    """Identify a card in a photo.

    Returns a dict:
      status:    "match" (one confident answer), "candidates" (a shortlist) or "not_found"
      reason:    short explanation of the decision
      matches:   list of {rank, card_id, name, set, score, image_path}
                 (1 item for "match", up to TOP_K for "candidates", empty for "not_found")
      ocr:       what OCR read, or None
      flipped:   whether the card was upside down
      timing_ms: time per stage
    """
    timing = {}
    t0 = time.perf_counter()

    # 1. Crop
    card, problem = crop_card(load_image(image))
    timing["crop"] = (time.perf_counter() - t0) * 1000
    if card is None:
        return _result("not_found", f"no card detected ({problem})", [], None, False, timing)

    # 2. Search, trying both orientations
    t1 = time.perf_counter()
    card, results, flipped = best_orientation(card)
    timing["search"] = (time.perf_counter() - t1) * 1000

    if results[0]["score"] < MIN_SCORE:
        reason = f"best score {results[0]['score']:.3f} is below {MIN_SCORE}"
        return _result("not_found", reason, [], None, flipped, timing)

    # 3. Read the collector number and re-rank
    t2 = time.perf_counter()
    reading = read_number(card)
    by_id = {r["card_id"]: r for r in results}
    order, ocr_outcome = rerank([r["card_id"] for r in results], reading)
    results = [by_id[c] for c in order]
    for i, r in enumerate(results, start=1):
        r["rank"] = i
    timing["ocr"] = (time.perf_counter() - t2) * 1000

    # 4. Decide how confident to be
    margin = results[0]["score"] - results[1]["score"]
    number_matches = sum(
        1 for r in results
        if reading and printed_key(r["card_id"]) == (reading["number"], reading["total"])
    )
    ocr_decides = (
        ocr_outcome == "matched number and total"
        and number_matches == 1
        and reading["confidence"] >= MIN_OCR_CONFIDENCE
    )

    if ocr_decides:
        status = "match"
        reason = f"collector number {reading['number']}/{reading['total']} matched one candidate"
        matches = results[:1]
    elif ocr_outcome == "no reading" and margin >= CONFIDENT_MARGIN:
        status = "match"
        reason = f"clear visual match (margin {margin:.3f})"
        matches = results[:1]
    else:
        status = "candidates"
        reason = f"not certain ({ocr_outcome}, margin {margin:.3f}); showing closest matches"
        matches = results[:TOP_K]

    timing["total"] = (time.perf_counter() - t0) * 1000
    return _result(status, reason, add_image_paths(matches), reading, flipped, timing)