# clarity/embedding/

Turns card images into embeddings, builds a FAISS index over every reference card in `data/`, and searches it to find the cards that best match a cropped photo. **Owner: Samipya.**

## Files

| File | What it does |
|---|---|
| `clip_model.py` | `get_clip()` loads CLIP ViT-L/14-336 (`openai/clip-vit-large-patch14-336`) and its processor once per process, on the GPU. It sets the processor to squash each image to 336x336 instead of CLIP's default center crop, so the whole card is kept. Reads `HF_TOKEN` from `.env` if present. |
| `encoder.py` | `embed_image(path)`, `embed_images(paths)` and `embed_pil_images(images)` return L2-normalized embeddings of shape `[N, 768]` as a GPU tensor. |
| `build_index.py` | Embeds every card in `data/cards.parquet` that has an image, in batches of 32, and saves `embeddings.npy`, `card_ids.parquet` and an exact inner-product FAISS index `cards.faiss` to `data/index/`. Reuses saved embeddings if they match the catalog, unless `--reembed` is given. |
| `search.py` | `load_index()` loads the index, ids and card table once. `search(embedding, k=5)` returns the k closest cards, best first. |

```bash
python -m clarity.embedding.build_index             # reuse saved embeddings if valid
python -m clarity.embedding.build_index --reembed   # embed everything again
```

```python
from clarity.embedding.encoder import embed_image
from clarity.embedding.search import search

matches = search(embed_image("data/images/base1/base1-4.webp"), k=5)
```

## Suggested files (not written yet)

| File | What it would do |
|---|---|
| `confidence.py` | Decide whether to give one confident answer or fall back to showing the closest matches, for example using the margin between the top two scores. |

## Input and output

**Input (from cropping):** one upright RGB image at 600x825. If cropping returns "no card found", search is not run.

**Output (`search`):** a list of up to `k` cards (5 by default), best match first. Each entry is a dict:

| Field | Description |
|---|---|
| `rank` | 1 for the best match |
| `card_id` | TCGdex card id, e.g. `sv03.5-001` |
| `name` | Card name |
| `set` | Set name |
| `score` | Cosine similarity (higher is a closer match) |

**In progress:** the agreed handoff also includes `image_path`, the path to the reference card image under `data/`. `search()` doesn't return it yet. `identify()` in `clarity/pipeline.py` adds it to its matches.
