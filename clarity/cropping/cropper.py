import cv2
import numpy as np

def detect_card(image_path):
    # 1. Load the image
    img = cv2.imread(image_path)
    orig = img.copy()
    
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
        print("Card successfully detected!")
    else:
        print("No card detected. Try a higher contrast background.")



def _debug_steps(img, median, thresh, morph, contours, best_contour):
    """Pictures and numbers showing how find_card decided. Only used when debug=True.

    Colors (BGR): green = chosen, orange = too small, red = wider than tall,
    gray = big and upright enough, but smaller than the chosen blob.
    """
    colors = {"chosen": (0, 200, 0), "too small": (0, 140, 255),
              "wider than tall": (0, 0, 230), "smaller than the chosen blob": (160, 160, 160)}
    line = max(2, round(max(img.shape[:2]) / 300))        # visible at any image size

    contours_img, candidates = img.copy(), []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if best_contour == (x, y, w, h):
            why = None
        elif area <= 5000:
            why = "too small"
        elif h / w < 1.0:
            why = "wider than tall"
        else:
            why = "smaller than the chosen blob"
        candidates.append({"area": float(area), "x": x, "y": y, "w": w, "h": h,
                           "kept": why is None, "why_rejected": why})
        color = colors[why or "chosen"]
        cv2.drawContours(contours_img, [c], -1, color, line)
        cv2.putText(contours_img, f"{area:.0f}", (x, max(y - line * 3, line * 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, line * 0.4, color, line)

    box_img = img.copy()
    if best_contour is not None:
        x, y, w, h = best_contour
        cv2.rectangle(box_img, (x, y), (x + w, y + h), colors["chosen"], line * 2)

    return {"blurred": median, "mask": thresh, "closed": morph,
            "contours": contours_img, "box": box_img, "candidates": candidates}


def find_card(image_bytes, debug=False):
    """Find the card in an encoded image (PNG/JPEG bytes or a file-like object).

    Returns the card as a BGR NumPy array of shape (825, 600, 3), or None if no card
    is found. Raises ValueError if the bytes can't be decoded as an image.

    With debug=True, returns (card or None, steps): steps holds BGR images of each stage
    ("blurred", "mask", "closed", "contours", "box") and a "candidates" list.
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

    
    best_contour = None
    max_area = 5000

    for c in contours:
        area = cv2.contourArea(c)
        if area > max_area:
            x, y, w, h = cv2.boundingRect(c)
            if (h / w) >= 1.0:  
                max_area = area
                best_contour = (x, y, w, h)

    if best_contour is None:
        print("No card detected.")
        if debug:
            return None, _debug_steps(img, median, thresh, morph, contours, best_contour)
        return None

    x, y, w, h = best_contour
    cropped = img[y : y + h, x : x + w]
    cropped = cv2.resize(cropped, (600, 825), interpolation=cv2.INTER_AREA)

    if debug:
        return cropped, _debug_steps(img, median, thresh, morph, contours, best_contour)
    return cropped
