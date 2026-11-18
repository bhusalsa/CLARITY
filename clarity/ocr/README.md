# clarity/ocr/

Reads the collector number printed at the bottom of a card (for example `4/102`) and uses it to re-rank CLIP's search candidates. This helps most with reprints, where CLIP finds the right Pokémon but the wrong printing. **Owner: Samipya.**

## Files

| File | What it does |
|---|---|
| `read_number.py` | `read_number(card_image)` OCRs the bottom 10% of a flattened card with EasyOCR and returns the number, set total, confidence and raw text, or `None`. `rerank(candidates, reading)` moves candidates whose printed number and set total match the reading to the front, then falls back to matching the number only, and keeps CLIP's order otherwise. |

```python
from PIL import Image
from clarity.embedding.encoder import embed_pil_images
from clarity.embedding.search import search
from clarity.ocr.read_number import read_number, rerank

card = Image.open("data/images/base1/base1-4.webp")    # a flattened, upright card
candidates = [m["card_id"] for m in search(embed_pil_images([card]), k=10)]

reading = read_number(card)                 # dict with number, total, confidence, raw; or None
new_order, what_happened = rerank(candidates, reading)
```

## Status

**In progress.** Only the upper bound has been measured, assuming a perfect reading of the collector number. With a perfect number and set total, top-1 rises from 93.2% to 99.7% on the synthetic set and from 57.6% to 89.6% on TCG-AR (`notebooks/eval_synthetic.ipynb`). Accuracy with real OCR readings hasn't been measured yet.

Requires `easyocr` (in `requirements.txt`). The OCR model downloads on first use.
