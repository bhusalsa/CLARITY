"""End-to-end card identification: photo in, one card, a shortlist, or "not found" out."""

import base64
import io
import time
import cv2
from clarity.cropping.cropper import find_card
from PIL import Image, ImageOps

from clarity.config import (
    CARD_SIZE, CONFIDENT_MARGIN, EVAL_K, MIN_SCORE, TOP_K,
)
from clarity.embedding.encoder import embed_pil_images
from clarity.embedding.search import load_index, search
from clarity.ocr.read_number import bottom_strip, order_by_found, verify_candidates

THUMB_SIDE = 200      # debug images: longest side of the thumbnail shown on the page
LARGE_SIDE = 800      # ... and of the version opened in the overlay
JPEG_QUALITY = 85


def load_image(image):
    """Open a file path, raw bytes (for example an upload) or a PIL image as RGB.

    Files and bytes are turned upright using their EXIF orientation tag, so phone photos
    saved sideways come in the right way up. PIL images are used as given.
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        image = io.BytesIO(image)
    with Image.open(image) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def crop_card(photo, debug=False):
    """Run the cropper (clarity.cropping.cropper.find_card) on a photo.

    Returns (card, note, full_res):
      card:     RGB PIL image of CARD_SIZE, used for search; the whole photo resized
                if the cropper found nothing
      note:     None when the cropper found a card, "full photo" when it didn't
      full_res: the cropper's box cut from the photo at its original resolution (used
                for OCR), or the whole photo if the cropper found nothing
    With debug=True, returns (card, note, full_res, steps), where steps holds the
    cropper's intermediate images and candidates (None if the image couldn't be decoded).
    """
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")        # same pixels, so the cropper's box fits the photo
    steps = None
    try:
        if debug:
            cropped, box, steps = find_card(buffer.getvalue(), debug=True, return_box=True)
        else:
            cropped, box = find_card(buffer.getvalue(), return_box=True)
    except ValueError:
        cropped, box = None, None

    if cropped is None:
        card, note, full_res = photo.resize(CARD_SIZE), "full photo", photo
    else:
        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)     # OpenCV gives BGR; the encoder needs RGB
        card, note = Image.fromarray(rgb).resize(CARD_SIZE), None
        x, y, w, h = box
        full_res = photo.crop((x, y, x + w, y + h))
    return (card, note, full_res, steps) if debug else (card, note, full_res)


def best_view(views, return_all=False):
    """Search each view upright and turned 180 degrees, and keep the best match.

    `views` is a list of (label, image) pairs, for example [("full photo", ...),
    ("cropper", ...)]. Each image is embedded and searched for the EVAL_K nearest cards.
    Returns (image, results, flipped, label) for the search whose top-1 score is highest.
    With return_all=True, also returns the list of every (image, results, flipped, label)
    searched, in search order.
    """
    images, info = [], []
    for label, image in views:
        for flipped in (False, True):
            images.append(image.rotate(180) if flipped else image)
            info.append((label, flipped))

    embeddings = embed_pil_images(images).cpu().numpy().astype("float32")
    best, searched = None, []
    for (label, flipped), image, embedding in zip(info, images, embeddings):
        results = search(embedding, k=EVAL_K)
        searched.append((image, results, flipped, label))
        if best is None or results[0]["score"] > best[1][0]["score"]:
            best = (image, results, flipped, label)
    return (*best, searched) if return_all else best


def add_image_paths(results):
    """Add each card's reference image path (relative to DATA) to search results, in place."""
    _, _, cards = load_index()
    for r in results:
        r["image_path"] = str(cards.loc[r["card_id"], "local_image_path"])
    return results


def _result(status, reason, matches, reading, flipped, timing, crop=None):
    """The result dict returned by identify()."""
    return {"status": status, "reason": reason, "matches": matches,
            "ocr": reading, "flipped": flipped, "timing_ms": timing, "crop": crop}


# --------------------------------------------------------------------------- debug output

def _data_url(image, max_side=None):
    """A PIL image as a base64 JPEG data URL, shrunk so its longest side is at most max_side."""
    image = image.convert("RGB")
    if max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _sizes(image):
    """Thumbnail for the page and a large version for the overlay."""
    return {"thumb": _data_url(image, THUMB_SIDE), "large": _data_url(image, LARGE_SIDE)}


CROPPER_STEPS = ("blurred", "mask", "closed", "edges", "contours", "box")


def _cropper_debug(steps):
    """The cropper's stage images (BGR or single-channel NumPy) as data URLs, plus its candidates."""
    if steps is None:
        return None
    images = {}
    for name in CROPPER_STEPS:
        arr = steps[name]
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB if arr.ndim == 2 else cv2.COLOR_BGR2RGB)
        images[name] = _sizes(Image.fromarray(rgb))
    return {"images": images, "candidates": steps["candidates"]}


def _debug(photo, crop, searched, winner, card, clip_results, ocr=None, cropper_steps=None):
    """Everything the "Behind the scenes" page shows, built after timing has stopped."""
    win_label, win_flipped = winner
    clip_margin = clip_results[0]["score"] - clip_results[1]["score"] if len(clip_results) > 1 else None
    return {
        "photo": _sizes(photo),
        "crop": _sizes(crop) if crop is not None else None,
        "cropper": _cropper_debug(cropper_steps),
        "views": [{
            "label": label,
            "flipped": flipped,
            "top1": {k: results[0][k] for k in ("card_id", "name", "score")},
            "winner": (label, flipped) == (win_label, win_flipped),
            "image": _sizes(image),
        } for image, results, flipped, label in searched],
        "card": _sizes(card),
        "clip_margin": clip_margin,
        "candidates": add_image_paths([dict(r) for r in clip_results]),
        "ocr_strip": ocr,
    }


def identify(image, debug=False):
    """Identify the card in a photo: one card, a shortlist, or "not found".

    `image` is a file path, raw bytes or a PIL image. The steps are:
      1. Crop: run the cropper; the full photo is always kept as a second view.
      2. Search: search every view upright and turned 180 degrees with CLIP and FAISS,
         and keep the view with the best top-1 score (best_view).
      3. OCR: read the bottom of the winning image at full resolution (the cropper's box,
         or the whole photo) and move candidates whose number/total appear first.
      4. Decide: "not_found" if the best score is below MIN_SCORE; "match" if OCR confirmed
         exactly one candidate, or if no candidate was confirmed and CLIP's top-1 leads
         top-2 by at least CONFIDENT_MARGIN; otherwise "candidates".

    Returns a dict:
      status:    "match", "candidates" or "not_found"
      reason:    short explanation of the decision
      matches:   list of {rank, card_id, name, set, score, image_path}
                 (1 item for "match", up to TOP_K for "candidates", empty for "not_found")
      ocr:       {"text": cleaned OCR pieces joined by " | ", "outcome": "one candidate
                 matched", "several matched" or "no match"}, or None if OCR didn't run
      flipped:   whether the winning view was turned 180 degrees
      timing_ms: milliseconds per stage
      crop:      which view won: "full photo" or "cropper"

    With debug=True, the result also has a "debug" key with every intermediate step as
    JPEG data URLs and numbers, for the app's "Behind the scenes" panel.
    """
    timing = {}
    t0 = time.perf_counter()

    # 1. Crop, keeping the full photo as an alternative
    photo = load_image(image)
    if debug:
        card, crop_note, full_res, cropper_steps = crop_card(photo, debug=True)
    else:
        card, crop_note, full_res = crop_card(photo)
    cropper_output = card if crop_note is None else None
    views = [("full photo", photo.resize(CARD_SIZE))]
    if crop_note is None:                       # the cropper found something
        views.append(("cropper", card))
    timing["crop"] = (time.perf_counter() - t0) * 1000

    # 2. Search every view in both orientations; keep the best match
    t1 = time.perf_counter()
    if debug:
        card, results, flipped, crop_used, searched = best_view(views, return_all=True)
    else:
        card, results, flipped, crop_used = best_view(views)
    clip_results = [dict(r) for r in results] if debug else None   # before OCR re-ranks them
    timing["search"] = (time.perf_counter() - t1) * 1000

    if results[0]["score"] < MIN_SCORE:
        reason = f"best score {results[0]['score']:.3f} is below {MIN_SCORE}"
        result = _result("not_found", reason, [], None, flipped, timing, crop_used)
        if debug:
            result["debug"] = _debug(photo, cropper_output, searched, (crop_used, flipped),
                                     card, clip_results, cropper_steps=cropper_steps)
        return result

    # 3. Look for each candidate's collector number in the OCR text, and re-rank.
    # One OCR pass; order_by_found is the same rule rerank_verified uses.
    t2 = time.perf_counter()
    clip_margin = results[0]["score"] - results[1]["score"]   # CLIP's own confidence, before OCR reorders
    ids = [r["card_id"] for r in results]
    # OCR reads the original pixels, not the 600x825 search image: the cropper's region at
    # full resolution if that view won, otherwise the whole photo; turned like the winner.
    ocr_image = full_res if crop_used == "cropper" else photo
    if flipped:
        ocr_image = ocr_image.rotate(180)
    found, ocr_text = verify_candidates(ocr_image, ids)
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
    result = _result(status, reason, add_image_paths(matches), reading, flipped, timing, crop_used)
    if debug:
        strip = Image.fromarray(bottom_strip(ocr_image))    # the same strip ocr_texts reads
        ocr = {"image": _data_url(strip),
               "source": _sizes(ocr_image), "source_size": list(ocr_image.size),
               "source_from": "cropper region, full resolution" if crop_used == "cropper" else "whole photo",
               "text": ocr_text, "found": found, "outcome": ocr_outcome}
        result["debug"] = _debug(photo, cropper_output, searched, (crop_used, flipped),
                                 card, clip_results, ocr, cropper_steps)
    return result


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