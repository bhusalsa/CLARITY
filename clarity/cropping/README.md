# clarity/cropping/

Finds the card in a photo and cuts it out as an upright image that matches the reference images, so the search can use it. **Owner: Tiernan.**

## `cropper.py`

`find_card(image_bytes, debug=False, return_box=False)` takes an encoded image (PNG or JPEG bytes, or a file-like object) and returns the card as a BGR NumPy array of shape (825, 600, 3), or `None` if it finds no card. It raises `ValueError` if the bytes cannot be decoded.

How it chooses the card:

1. **Gray-region candidates:** median blur (21), keep pixels between 70 and 200 on every channel, then close holes with a 31x31 kernel. Every outer contour is a candidate.
2. **Edge candidates:** grayscale, Gaussian blur (5x5), Canny edges with thresholds from the median brightness (0.66 and 1.33 times it), dilation and a 7x7 closing, so a card's outline becomes one shape. Every outer contour is a candidate.
3. **Hard limits:** a candidate must cover at least 0.5% of the image (`MIN_AREA_SHARE`) and be taller than it is wide.
4. **Score:** a weighted sum of how close its height-to-width ratio is to a card's 88/63 (weight 0.30), how rectangular it is (0.25), how much of its bounding box it fills (0.20) and its size, capped at 15% of the image (0.25). A box touching the image border loses 0.30, unless it covers most of the image. Near-duplicates from the two sources (overlap above 0.8) are merged, keeping the higher score.
5. **Crop:** the best-scoring candidate's upright bounding box is cut out and resized to 600x825.

The weights and limits are named constants at the top of the file.

Optional extras come after the card, always in this order:

| Arguments | Returns |
|---|---|
| neither | `card` |
| `return_box=True` | `(card, box)`: the box is `(x, y, w, h)` in the image's pixels, or `None` |
| `debug=True` | `(card, steps)`: images of each stage (`blurred`, `mask`, `closed`, `edges`, `contours`, `box`) and a `candidates` list with each candidate's source, score and score parts |
| both | `(card, box, steps)` |

`detect_card(image_path)` is an earlier edge-based approach; it is not used.

## How the pipeline uses it

`crop_card()` in `clarity/pipeline.py` sends the photo to `find_card()` with `return_box=True`. It uses the 600x825 crop for search, and the same box cut from the original photo at full resolution for OCR. The full photo is always searched as well, so a wrong crop does not prevent a correct answer. Messages are logged at debug level, not printed.

## Known limitations

- The box is upright, so a tilted card keeps some background in its corners. A perspective warp from the card's four corners would remove it.
- When several cards are visible, the highest-scoring region is not always the intended card.
