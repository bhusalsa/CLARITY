# from pathlib import Path

# import numpy as np
# import pandas as pd
# from tqdm import tqdm

# from clarity.embedding.encoder import embed_images   # adjust to the file your functions live in

# # Repo root, whether the notebook runs from the root or from notebooks/
# ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
# DATA = ROOT / "data"

# cards = pd.read_parquet(DATA / "cards.parquet")

# # Keep only cards that have an image
# has_image = cards["local_image_path"].notna() & (cards["local_image_path"] != "")
# cards = cards[has_image].reset_index(drop=True)

# paths = [DATA / p for p in cards["local_image_path"]]
# ids = cards["id"].tolist()

# BATCH_SIZE = 32
# chunks = []

# for start in tqdm(range(0, len(paths), BATCH_SIZE)):
#     batch_paths = paths[start:start + BATCH_SIZE]
#     batch_embeddings = embed_images(batch_paths)
#     chunks.append(batch_embeddings.cpu().numpy())

# all_embeddings = np.concatenate(chunks).astype("float32")

# print("Embeddings:", all_embeddings.shape)
# print("IDs:", len(ids))
# assert all_embeddings.shape == (len(ids), 768)

# out_dir = DATA / "index"
# out_dir.mkdir(parents=True, exist_ok=True)
# np.save(out_dir / "embeddings.npy", all_embeddings)
# pd.DataFrame({"id": ids}).to_parquet(out_dir / "card_ids.parquet", index=False)

# print("Saved to", out_dir)


"""Build the reference index: embed every card image, then build and save a FAISS index.

Run from the repo root:
    python -m clarity.embedding.build_index             # reuse saved embeddings if valid
    python -m clarity.embedding.build_index --reembed   # embed everything again
"""

import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

from clarity.embedding.encoder import embed_images   # adjust to the file your functions live in

ROOT = Path(__file__).resolve().parents[2]   # clarity/embedding/build_index.py -> repo root
DATA = ROOT / "data"
INDEX_DIR = DATA / "index"
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
IDS_FILE = INDEX_DIR / "card_ids.parquet"
FAISS_FILE = INDEX_DIR / "cards.faiss"

BATCH_SIZE = 32
DIM = 768


def load_catalog():
    """Return (paths, ids) for every card that has an image, in a fixed order."""
    cards = pd.read_parquet(DATA / "cards.parquet")
    has_image = cards["local_image_path"].notna() & (cards["local_image_path"] != "")
    cards = cards[has_image].reset_index(drop=True)
    paths = [DATA / p for p in cards["local_image_path"]]
    ids = cards["id"].tolist()
    return paths, ids


def embed_catalog(paths):
    """Embed all images in batches and return a float32 array of shape [N, 768]."""
    chunks = []
    for start in tqdm(range(0, len(paths), BATCH_SIZE), desc="Embedding"):
        batch = embed_images(paths[start:start + BATCH_SIZE])
        chunks.append(batch.cpu().numpy())
    return np.concatenate(chunks).astype("float32")


def saved_embeddings_match(ids):
    """True if saved embeddings exist and were made for exactly these card ids, in order."""
    if not (EMBEDDINGS_FILE.exists() and IDS_FILE.exists()):
        return False
    saved_ids = pd.read_parquet(IDS_FILE)["id"].tolist()
    return saved_ids == ids


def build_faiss(embeddings):
    """Exact inner-product index; equals cosine similarity for normalized vectors."""
    index = faiss.IndexFlatIP(DIM)
    index.add(embeddings)
    return index


def main():
    parser = argparse.ArgumentParser(description="Embed the card catalog and build the FAISS index.")
    parser.add_argument("--reembed", action="store_true",
                        help="embed every card again even if saved embeddings exist")
    args = parser.parse_args()

    paths, ids = load_catalog()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Embeddings: reuse if valid, otherwise compute and save
    if not args.reembed and saved_embeddings_match(ids):
        print("Reusing saved embeddings from", EMBEDDINGS_FILE)
        embeddings = np.load(EMBEDDINGS_FILE).astype("float32")
    else:
        print(f"Embedding {len(paths)} cards...")
        embeddings = embed_catalog(paths)
        np.save(EMBEDDINGS_FILE, embeddings)
        pd.DataFrame({"id": ids}).to_parquet(IDS_FILE, index=False)
        print("Saved embeddings to", EMBEDDINGS_FILE)

    assert embeddings.shape == (len(ids), DIM), f"Unexpected shape {embeddings.shape}"

    # 2. FAISS index
    index = build_faiss(embeddings)
    assert index.ntotal == len(ids)
    faiss.write_index(index, str(FAISS_FILE))
    print(f"FAISS index with {index.ntotal} vectors saved to {FAISS_FILE}")

    # 3. Quick check: a few cards should find themselves first
    sample = embeddings[:5]
    scores, positions = index.search(sample, 1)
    for i in range(len(sample)):
        found = ids[positions[i][0]]
        print(f"  {ids[i]:>15} -> {found:>15}  score {scores[i][0]:.4f}")


if __name__ == "__main__":
    main()