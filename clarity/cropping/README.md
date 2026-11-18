# clarity/cropping/

Finds the card in a user's photo and turns it into a clean, flat, upright image that matches the reference images, so the embedding half can search with it. **Owner: Tiernan.**

## Files

| File | What it does |
|---|---|
| `pipeline.py` | Prototype. `detect_card(image_path)` finds the largest outline with edge detection. `find_card(filename)` finds card-shaped regions by color thresholding. Both draw the result and show it in `cv2.imshow` windows; neither returns anything yet. |

**Can't be imported yet.** `pipeline.py` calls `find_card("test_photos/image3.png")` at import time and opens windows, so importing it fails when that file is missing. This is on Tiernan's list.

## Suggested files (not written yet)

| File | What it would do |
|---|---|
| `detect.py` | Find the card in the photo and locate its four corners. |
| `rectify.py` | Warp the card region to a flat 600x825 image using the four corners. |
| `orient.py` | Rotate the card so it is upright. On the TCG-AR test set, upside-down cards drop from 66.0% to 4.9% top-1 if not rotated (`notebooks/eval_tcgar.ipynb`). |

Until these exist, the evaluations warp cards from known corners themselves: `flatten()` in `clarity/evaluation/synthetic.py`, and a few lines of OpenCV in `notebooks/eval_tcgar.ipynb`.

**Where the cropper plugs in.** `crop_card(photo)` in `clarity/pipeline.py` (not this folder's `pipeline.py`) is a placeholder that only resizes the photo. Replace it with a call to the cropper. It must return `(card image, None)`, with the card as an RGB PIL image at 600x825, or `(None, reason)` when no card is found. The pipeline already tries both orientations, so a card that comes out upside down is still handled.

## Input and output

**Input:** a photo of a single card, as taken by a user (any size, angle or background).

**Output (to embedding):** exactly one of:

- **A crop:** one upright RGB image at 600x825, the same size as the TCGdex reference images.
- **"No card found":** no card could be detected in the photo. Search is not run.
