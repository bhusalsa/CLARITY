import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---- Choosing between candidate blobs (used by find_card) -------------------------------
CARD_ASPECT = 88 / 63          # height / width of a Pokemon card (88 x 63 mm)
ASPECT_TOLERANCE = 0.5         # h/w this far from CARD_ASPECT scores 0 for aspect
MIN_AREA_SHARE = 0.005          # hard limit: a candidate must cover at least .5% of the image
SIZE_FULL_SHARE = 0.15         # size part reaches 1 at 15% of the image, so huge regions don't win on size alone
BORDER_MARGIN = 0.01           # a box within 1% of the width/height of an edge "touches the border"
BORDER_OK_SHARE = 0.6          # ...but no penalty if the box covers at least 60% of the image (photo is mostly card)
DUPLICATE_IOU = 0.8            # gray and edge candidates overlapping more than this are the same blob
WEIGHT_ASPECT = 0.30           # weight of: closeness of h/w to a card's shape
WEIGHT_RECT = 0.25             # weight of: contour area / its rotated rectangle's area
WEIGHT_FILL = 0.20             # weight of: contour area / upright bounding box area
WEIGHT_SIZE = 0.25             # weight of: capped share of the image
BORDER_PENALTY = 0.30          # subtracted if the box touches the image border
EDGE_CLOSE_KERNEL = 7          # closing kernel that joins a card's outline into one shape


def detect_card(image_path):
    # 1. Load the image
    img = cv2.imread(image_path)

    # 2. Pre-process: Grayscale, Blur, and Edge Detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 150)

    # 3. Find contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by size and keep the largest ones
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    card_contour = None
    for c in contours:
        # Approximate the contour perimeter
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        # A card will have 4 corner points
        #if len(approx) == 4:
        if True:
            card_contour = approx
            break

    if card_contour is not None:
        # Draw a bounding box around the detected card
        cv2.drawContours(img, [card_contour], -1, (0, 255, 0), 3)
        logger.debug("Card successfully detected!")
    else:
        logger.debug("No card detected. Try a higher contrast background.")


def _edge_map(img):
    """Card outlines from edges: Canny with thresholds from the median brightness, then
    dilate and close so each outline becomes one closed shape."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    m = float(np.median(blurred))
    edges = cv2.Canny(blurred, int(max(0, 0.66 * m)), int(min(255, 1.33 * m)))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (EDGE_CLOSE_KERNEL, EDGE_CLOSE_KERNEL))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def _score(contour, image_shape):
    """How card-like a contour is. Returns (score, parts), or (None, reason) if it fails
    a hard limit."""
    img_h, img_w = image_shape[:2]
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)
    share = area / (img_w * img_h)
    if share < MIN_AREA_SHARE:
        return None, "too small"
    if h / w < 1.0:
        return None, "wider than tall"

    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
    parts = {
        "aspect": 1 - min(1, abs(h / w - CARD_ASPECT) / ASPECT_TOLERANCE),
        "rect": min(1.0, area / (rw * rh)) if rw * rh else 0.0,
        "fill": area / (w * h),
        "size": min(1.0, share / SIZE_FULL_SHARE),
    }
    touches = (x <= BORDER_MARGIN * img_w or y <= BORDER_MARGIN * img_h
               or x + w >= (1 - BORDER_MARGIN) * img_w or y + h >= (1 - BORDER_MARGIN) * img_h)
    parts["border"] = -BORDER_PENALTY if touches and (w * h) / (img_w * img_h) < BORDER_OK_SHARE else 0.0
    score = (WEIGHT_ASPECT * parts["aspect"] + WEIGHT_RECT * parts["rect"]
             + WEIGHT_FILL * parts["fill"] + WEIGHT_SIZE * parts["size"] + parts["border"])
    return score, parts


def _iou(a, b):
    """Overlap of two (x, y, w, h) boxes: intersection over union."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def _choose(contours_by_source, image_shape):
    """Score every candidate from every source, drop near-duplicates, keep the best.

    Returns (best box or None, list of candidate dicts for debugging).
    """
    candidates = []
    for source, contours in contours_by_source.items():
        for c in contours:
            score, parts = _score(c, image_shape)
            x, y, w, h = cv2.boundingRect(c)
            candidates.append({"source": source, "contour": c, "area": float(cv2.contourArea(c)),
                               "x": x, "y": y, "w": w, "h": h, "score": score,
                               "parts": parts if score is not None else None,
                               "kept": False, "why_rejected": None if score is not None else parts})

    scored = sorted((c for c in candidates if c["score"] is not None), key=lambda c: -c["score"])
    kept_boxes = []
    for c in scored:
        box = (c["x"], c["y"], c["w"], c["h"])
        if any(_iou(box, k) > DUPLICATE_IOU for k in kept_boxes):
            c["why_rejected"] = "duplicate of a higher-scoring box"
        else:
            kept_boxes.append(box)
            c["why_rejected"] = "lower score"
    if not scored:
        return None, candidates
    best = scored[0]
    best["kept"], best["why_rejected"] = True, None
    return (best["x"], best["y"], best["w"], best["h"]), candidates


def _debug_steps(img, median, thresh, morph, edges, candidates, best_contour):
    """Pictures and numbers showing how find_card decided. Only used when debug=True.

    In the "contours" picture: green = chosen; gray-mask candidates in orange and edge
    candidates in magenta (thick if they passed the hard limits, thin if not), each
    scored candidate labelled with its score.
    """
    chosen, source_colors = (0, 200, 0), {"gray": (0, 140, 255), "edges": (255, 0, 255)}
    line = max(2, round(max(img.shape[:2]) / 300))        # visible at any image size

    contours_img = img.copy()
    for c in sorted(candidates, key=lambda c: c["kept"]):  # draw the chosen one last, on top
        color = chosen if c["kept"] else source_colors[c["source"]]
        thick = line * 2 if c["kept"] else (line if c["score"] is not None else max(1, line // 2))
        cv2.drawContours(contours_img, [c["contour"]], -1, color, thick)
        if c["score"] is not None:
            cv2.putText(contours_img, f"{c['score']:.2f}", (c["x"], max(c["y"] - line * 3, line * 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, line * 0.4, color, line)

    box_img = img.copy()
    if best_contour is not None:
        x, y, w, h = best_contour
        cv2.rectangle(box_img, (x, y), (x + w, y + h), chosen, line * 2)

    table = [{k: v for k, v in c.items() if k != "contour"} for c in candidates]
    return {"blurred": median, "mask": thresh, "closed": morph, "edges": edges,
            "contours": contours_img, "box": box_img, "candidates": table}


def find_card(image_bytes, debug=False, return_box=False):
    """Find the card in an encoded image (PNG/JPEG bytes or a file-like object).

    Returns the card as a BGR NumPy array of shape (825, 600, 3), or None if no card
    is found. Raises ValueError if the bytes can't be decoded as an image.

    Optional extras are added after the card, always in this order:
      return_box=True: box = (x, y, w, h) of the chosen region in the decoded image's
                       pixels, or None if no card is found
      debug=True:      steps = BGR images of each stage ("blurred", "mask", "closed",
                       "edges", "contours", "box") and a "candidates" list
    So the return value is:
      neither:          card
      return_box only:  (card, box)
      debug only:       (card, steps)
      both:             (card, box, steps)

    Candidates come from two sources: the gray mask (mid-gray regions) and edges (Canny
    outlines). Each one that is big enough and taller than wide gets a card-likeness score
    (see the constants at the top), and the highest score is kept.
    """
    if hasattr(image_bytes, "read"):
        image_bytes = image_bytes.read()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image from the provided byte stream.")

    # background smoothing
    median = cv2.medianBlur(img, 21)
    thresh = cv2.inRange(median, (70, 70, 70), (200, 200, 200))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # second source of candidates: card outlines from edges
    edges = _edge_map(img)
    edge_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # choose the most card-like candidate from both sources
    best_contour, candidates = _choose({"gray": contours, "edges": edge_contours}, img.shape)

    if best_contour is None:
        logger.debug("No card detected.")
        cropped = None
    else:
        x, y, w, h = best_contour
        cropped = img[y : y + h, x : x + w]
        cropped = cv2.resize(cropped, (600, 825), interpolation=cv2.INTER_AREA)

    if not (debug or return_box):
        return cropped
    extras = (best_contour,) if return_box else ()
    if debug:
        extras += (_debug_steps(img, median, thresh, morph, edges, candidates, best_contour),)
    return (cropped, *extras)
