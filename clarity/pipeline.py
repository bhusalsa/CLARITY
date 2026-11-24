"""End-to-end card identification: photo in, one card, a shortlist, or "not found" out."""

import io
import time
import cv2
from clarity.cropping.cropper import find_card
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
    """Crop with Tiernan's cropper, falling back to the whole photo if it finds nothing.

    Returns (card, note): card is an RGB PIL image of CARD_SIZE, and note is None when
    the cropper worked, or "full photo" when the fallback was used.
    """
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")
    try:
        cropped = find_card(buffer.getvalue())
    except ValueError:
        cropped = None

    if cropped is None:
        return photo.resize(CARD_SIZE), "full photo"

    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)     # OpenCV gives BGR; the encoder needs RGB
    return Image.fromarray(rgb).resize(CARD_SIZE), None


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


def _result(status, reason, matches, reading, flipped, timing, crop=None):
    return {"status": status, "reason": reason, "matches": matches,
            "ocr": reading, "flipped": flipped, "timing_ms": timing, "crop": crop}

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
    card, crop_note = crop_card(load_image(image))
    timing["crop"] = (time.perf_counter() - t0) * 1000
    crop_used = crop_note or "cropper"
    
    # 2. Search, trying both orientations
    t1 = time.perf_counter()
    card, results, flipped = best_orientation(card)
    timing["search"] = (time.perf_counter() - t1) * 1000

    if results[0]["score"] < MIN_SCORE:
        reason = f"best score {results[0]['score']:.3f} is below {MIN_SCORE}"
        return _result("not_found", reason, [], None, flipped, timing, crop_used)

    # 3. Read the collector number and re-rank
    t2 = time.perf_counter()
    clip_margin = results[0]["score"] - results[1]["score"]   # CLIP's own confidence, before OCR reorders
    reading = read_number(card)
    by_id = {r["card_id"]: r for r in results}
    order, ocr_outcome = rerank([r["card_id"] for r in results], reading)
    results = [by_id[c] for c in order]
    for i, r in enumerate(results, start=1):
        r["rank"] = i
    timing["ocr"] = (time.perf_counter() - t2) * 1000

    # 4. Decide how confident to be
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
    elif ocr_outcome == "no reading" and clip_margin >= CONFIDENT_MARGIN:
        status = "match"
        reason = f"clear visual match (margin {clip_margin:.3f})"
        matches = results[:1]
    else:
        status = "candidates"
        reason = f"not certain ({ocr_outcome}, margin {clip_margin:.3f}); showing closest matches"
        matches = results[:TOP_K]

    timing["total"] = (time.perf_counter() - t0) * 1000
    return _result(status, reason, add_image_paths(matches), reading, flipped, timing, crop_used)


def main():
    """Identify one card from the command line.

    Usage, from the repo root:
        python -m clarity.pipeline path/to/photo.jpg
        python -m clarity.pipeline path/to/photo.jpg --json
    """
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Identify a Pokémon card from a photo.")
    parser.add_argument("image", type=Path, help="path to the photo")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    if not args.image.exists():
        parser.error(f"file not found: {args.image}")

    result = identify(args.image)

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    print(f"\nStatus: {result['status']}")
    print(f"Reason: {result['reason']}")
    if result["flipped"]:
        print("The card was upside down.")
    if result["ocr"]:
        o = result["ocr"]
        print(f"OCR read: {o['number']}/{o['total']} (confidence {o['confidence']:.2f})")

    if result["matches"]:
        print()
        for m in result["matches"]:
            print(f"  {m['rank']}. {m['name']:<25} {m['set']:<28} {m['card_id']:<16} score {m['score']:.3f}")

    t = result["timing_ms"]
    print("\nTime: " + ", ".join(f"{stage} {ms:.0f} ms" for stage, ms in t.items()))


if __name__ == "__main__":
    main()