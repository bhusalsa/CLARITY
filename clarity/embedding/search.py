"""Search the saved FAISS index for the cards closest to an image embedding."""

from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]   # clarity/embedding/search.py -> repo root
DATA = ROOT / "data"
INDEX_DIR = DATA / "index"
CARDS = DATA / "cards.parquet"
IDS_FILE = INDEX_DIR / "card_ids.parquet"
FAISS_FILE = INDEX_DIR / "cards.faiss"


@lru_cache(maxsize=1)
def load_index():
    """Load the FAISS index, the card ids in index order, and the card table, once."""
    index = faiss.read_index(str(FAISS_FILE))
    ids = pd.read_parquet(IDS_FILE)["id"].tolist()
    cards = pd.read_parquet(CARDS).set_index("id")

    assert index.ntotal == len(ids), (
        f"Index has {index.ntotal} vectors but there are {len(ids)} ids; rebuild the index."
    )
    return index, ids, cards


def search(embedding, k=5):
    """Return the k closest cards to an embedding, best first.

    `embedding` can be a torch tensor or numpy array of shape [768] or [1, 768].
    Each result is a dict with rank, card_id, name, set and score.
    """
    index, ids, cards = load_index()

    if isinstance(embedding, torch.Tensor):
        embedding = embedding.detach().cpu().numpy()
    embedding = np.asarray(embedding, dtype="float32").reshape(1, -1)

    scores, positions = index.search(embedding, k)

    results = []
    for rank in range(k):
        card_id = ids[positions[0][rank]]
        row = cards.loc[card_id]
        results.append({
            "rank": rank + 1,
            "card_id": card_id,
            "name": row.get("name"),
            "set": row.get("set_name"),
            "score": float(scores[0][rank]),
        })
    return results