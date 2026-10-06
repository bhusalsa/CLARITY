# clarity/cropping/

Finds the card in a user's photo and turns it into a clean, flat, upright image that matches the reference images, so the embedding half can search with it. **Owner: Tiernan.**

## Suggested files

| File | What it would do |
|---|---|
| `detect.py` | Find the card in the photo and locate its four corners. |
| `rectify.py` | Warp the card region to a flat 600x825 image using the four corners. |
| `orient.py` | Rotate the card so it is upright. |
| `pipeline.py` | Photo in, clean crop or "no card found" out, by running detect, rectify and orient in order. |

## Input and output

**Input:** a photo of a single card, as taken by a user (any size, angle or background).

**Output (to embedding):** exactly one of:

- **A crop:** one upright RGB image at 600x825, the same size as the TCGdex reference images.
- **"No card found":** no card could be detected in the photo. Search is not run.
