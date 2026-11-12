# clarity/embedding/

Turns card images into embeddings, builds a FAISS index over every reference card in `data/`, and searches it to find the cards that best match a cropped photo. **Owner: Samipya.**

## Suggested files

| File | What it would do |
|---|---|
| `clip_model.py` | Load the CLIP model and processor (`openai/clip-vit-large-patch14-336`) once per process and share them through `get_clip()`. Requires a CUDA GPU. |
| `encoder.py` | Embed images with a swappable model (CLIP by default), so different models can be compared without changing the rest of the code. |
| `build_index.py` | Embed all reference cards listed in `data/cards.parquet` and build and save the FAISS index. |
| `search.py` | Given an image, return the top matching cards from the index. |
| `confidence.py` | Decide whether to give one confident answer or fall back to showing the closest matches. |

## Input and output

**Input (from cropping):** one upright RGB image at 600x825. If cropping returns "no card found", search is not run.

**Output (search):** a ranked list of up to five cards, best match first. Each entry has:

| Field | Description |
|---|---|
| `card_id` | TCGdex card id, e.g. `sv03.5-001` |
| `name` | Card name |
| `set` | Set name |
| `score` | Similarity score (higher is a closer match) |
| `image_path` | Path to the reference card image under `data/` |
