# clarity/ocr/

Checks CLIP's candidates against the collector number printed at the bottom of the card, for example `4/102`. This helps most with reprints, where CLIP finds the right Pokémon and artwork but the wrong printing. **Owner: Samipya.**

## How it works

`read_number.py`:

1. **`ocr_texts(card_image)`** cuts the bottom 25% of the image (`OCR_STRIP_FRACTION` in `clarity/config.py`) with `bottom_strip()`, resizes it to 1800 pixels wide in grayscale, and runs EasyOCR twice on it: once normally and once allowing only digits and `/`. It returns every piece of text found.
2. **`clean(text)`** upper-cases each piece, replaces characters OCR often confuses with digits (`O`, `Q` and `D` become `0`; `I`, `L`, `|`, `[`, `]` and `!` become `1`), and removes spaces around a slash.
3. **`number_variants(card_id)`** lists the strings a candidate's number could appear as, from the card table:
   - the number as printed in `localId` (for example `035`) and without leading zeros (`35`);
   - followed by `/` or by `1` (OCR often reads the slash as a 1);
   - followed by the set's official total.

   So card 2 of 106 gives `2/106` and `21106`. A card without a known total uses the number alone.
4. **`verify_candidates(card_image, candidates)`** checks every cleaned piece on its own against every candidate's variants. A variant only counts if no digit touches it on either side, so `2/106` does not match inside `12/106` or `2/1060`, and separate pieces are never joined into a number that was not printed. It returns `(found, text)`: the matching candidate ids in the order given, and the cleaned pieces joined by ` | `.
5. **`order_by_found(candidates, found)`** moves the found candidates to the front, keeping CLIP's order in each group, and returns `(new order, outcome)`. The outcome is `"one candidate matched"`, `"several matched"` or `"no match"`. `rerank_verified()` runs steps 4 and 5 in one call.

The pipeline gives OCR the winning image at full resolution: the cropper's region cut from the original photo, or the whole photo if the full-photo view won, turned 180 degrees if that view was flipped.

```python
from PIL import Image
from clarity.ocr.read_number import order_by_found, verify_candidates

card = Image.open("data/images/base1/base1-4.webp")
found, text = verify_candidates(card, ["base1-4", "base4-4", "lc-3"])
new_order, outcome = order_by_found(["base1-4", "base4-4", "lc-3"], found)
```

## Earlier approach

`read_number()`, `parse_number()` and `rerank()` read a single number from the strip and then compare it with the candidates. The pipeline no longer uses them; `notebooks/eval_ocr.ipynb` still does, to compare the two approaches.

## Results

On the end-to-end evaluation (`notebooks/eval_end_to_end.ipynb`), OCR found a candidate's number on 42.0% of the mild synthetic images and 2.0% of the medium ones, and on none of the harsh synthetic or TCG-AR single-card images. It turned 8 synthetic answers from wrong to right and none from right to wrong. With a perfect reading, the upper bound in `notebooks/eval_synthetic.ipynb` raises top-1 from 93.2% to 99.7% on the synthetic set cut from known corners. See the root README for details.

Requires `easyocr` (in `requirements.txt`). The OCR model downloads on first use.
