"""Checks the output of scripts/pull_tcgdex.py: the slim table loads and card images open.

Run with:  python -m pytest tests/
Skipped if data/ hasn't been pulled yet.
"""

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CARDS = DATA_DIR / "cards.parquet"

pytestmark = pytest.mark.skipif(not CARDS.exists(), reason="run scripts/pull_tcgdex.py first")


@pytest.fixture(scope="module")
def cards() -> pd.DataFrame:
    return pd.read_parquet(CARDS)


def test_cards_table_loads(cards):
    print(cards.shape, "| with local image:", cards["local_image_path"].notna().sum())
    assert len(cards) > 0
    assert cards["id"].is_unique
    for col in ["id", "name", "set_id", "series_id", "image_url", "local_image_path", "image_source"]:
        assert col in cards.columns


def test_card_image_opens(cards):
    card = cards[cards["local_image_path"].notna()].iloc[0]
    print(card[["id", "name", "set_name", "series_id", "rarity", "hp", "types"]].to_dict())
    with Image.open(DATA_DIR / card["local_image_path"]) as im:
        assert im.format == "WEBP"
        assert im.size == (600, 825)
