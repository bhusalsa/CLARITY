"""End-to-end card identification: photo in, one card, a shortlist, or "not found" out."""

import io
import time
import cv2
from clarity.cropping.cropper import find_card
from PIL import Image

from clarity.config import (
    CARD_SIZE, CONFIDENT_MARGIN, EVAL_K, MIN_SCORE, TOP_K,
)
from clarity.embedding.encoder import embed_pil_images
from clarity.embedding.search import load_index, search
from clarity.ocr.read_number import order_by_found, verify_candidates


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


def best_view(views):
    """Search every (label, image) view, each also turned 180 degrees; keep the best match.

    Returns (image, results, flipped, label) for the view whose top-1 score is highest.
    """
    images, info = [], []
    for label, image in views:
        for flipped in (False, True):
            images.append(image.rotate(180) if flipped else image)
            info.append((label, flipped))

    embeddings = embed_pil_images(images).cpu().numpy().astype("float32")
    best = None
    for (label, flipped), image, embedding in zip(info, images, embeddings):
        results = search(embedding, k=EVAL_K)
        if best is None or results[0]["score"] > best[1][0]["score"]:
            best = (image, results, flipped, label)
    return best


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
      ocr:       {"text": cleaned OCR pieces joined by " | ", "outcome": "one candidate
                 matched", "several matched" or "no match"}, or None if OCR didn't run
      flipped:   whether the card was upside down
      timing_ms: time per stage
    """
    timing = {}
    t0 = time.perf_counter()

    # 1. Crop, keeping the full photo as an alternative
    photo = load_image(image)
    card, crop_note = crop_card(photo)
    views = [("full photo", photo.resize(CARD_SIZE))]
    if crop_note is None:                       # the cropper found something
        views.append(("cropper", card))
    timing["crop"] = (time.perf_counter() - t0) * 1000

    # 2. Search every view in both orientations; keep the best match
    t1 = time.perf_counter()
    card, results, flipped, crop_used = best_view(views)
    timing["search"] = (time.perf_counter() - t1) * 1000

    if results[0]["score"] < MIN_SCORE:
        reason = f"best score {results[0]['score']:.3f} is below {MIN_SCORE}"
        return _result("not_found", reason, [], None, flipped, timing, crop_used)

    # 3. Look for each candidate's collector number in the OCR text, and re-rank.
    # One OCR pass; order_by_found is the same rule rerank_verified uses.
    t2 = time.perf_counter()
    clip_margin = results[0]["score"] - results[1]["score"]   # CLIP's own confidence, before OCR reorders
    ids = [r["card_id"] for r in results]
    found, ocr_text = verify_candidates(card, ids)
    order, ocr_outcome = order_by_found(ids, found)
    by_id = {r["card_id"]: r for r in results}
    results = [by_id[c] for c in order]
    reading = {"text": ocr_text, "outcome": ocr_outcome}
    timing["ocr"] = (time.perf_counter() - t2) * 1000

    # 4. Decide how confident to be
    if ocr_outcome == "one candidate matched":
        status = "match"
        reason = f"OCR confirmed {results[0]['card_id']}: its collector number is on the card"
        matches = results[:1]
    elif ocr_outcome == "several matched":
        status = "candidates"
        reason = f"OCR found the collector number of {len(found)} candidates; showing those"
        matches = results[:min(len(found), TOP_K)]
    elif clip_margin >= CONFIDENT_MARGIN:
        status = "match"
        reason = f"clear visual match (margin {clip_margin:.3f}); OCR matched no candidate"
        matches = results[:1]
    else:
        status = "candidates"
        reason = f"not certain (OCR matched no candidate, margin {clip_margin:.3f}); showing closest matches"
        matches = results[:TOP_K]

    for i, m in enumerate(matches, start=1):
        m["rank"] = i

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
        print(f"OCR: {o['outcome']} (text: {o['text'] or 'none'})")

    if result["matches"]:
        print()
        for m in result["matches"]:
            print(f"  {m['rank']}. {m['name']:<25} {m['set']:<28} {m['card_id']:<16} score {m['score']:.3f}")

    t = result["timing_ms"]
    print("\nTime: " + ", ".join(f"{stage} {ms:.0f} ms" for stage, ms in t.items()))


if __name__ == "__main__":
    main()