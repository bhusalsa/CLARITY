"""Tests for clarity/pipeline.py: identify() from photo in to match, shortlist or "not found" out.

Run from the repo root with:  python -m pytest tests/test_pipeline.py

Two groups:
- Decision logic: search and OCR are replaced with fixed results, so these run anywhere
  (no GPU, index or data needed) and check every status identify() can return.
- End to end: the real model, index and OCR on reference cards and TCG-AR crops.
  Skipped unless data/index/ exists and a CUDA GPU is available.
"""

import io

import pytest
import torch
from PIL import Image
from clarity.config import CARD_SIZE
from clarity.pipeline import crop_card

import clarity.ocr.read_number as ocr
import clarity.pipeline as pipeline
from clarity.config import (CARD_SIZE, CARDS, CONFIDENT_MARGIN, DATA, FAISS_FILE, MIN_SCORE,
                            TCGAR_DIR, TOP_K)

RESULT_KEYS = {"status", "reason", "matches", "ocr", "flipped", "timing_ms", "crop"}
MATCH_KEYS = {"rank", "card_id", "name", "set", "score", "image_path"}


# --------------------------------------------------------------------------- helpers

def candidates(scores):
    """Fake search results: card-1, card-2, ... with the given scores, best first."""
    return [{"rank": i, "card_id": f"card-{i}", "name": f"Card {i}", "set": "Test Set", "score": s}
            for i, s in enumerate(scores, start=1)]


@pytest.fixture
def fake(monkeypatch):
    """Replace search and OCR with fixed answers. Returns a function to set them.

    `found` is the list of candidate ids whose collector number OCR "saw" on the card;
    the real re-ranking (order_by_found) and decision logic still run.
    """
    calls = {"search": 0, "ocr": 0}

    def setup(results, found=(), ocr_text="", flipped=False):
        def fake_view(views, return_all=False):
            calls["search"] += 1
            label, image = views[-1]
            best = (image, [dict(r) for r in results], flipped, label)
            return (*best, [best]) if return_all else best
        
        def fake_verify(card, candidate_ids):
            calls["ocr"] += 1
            return [c for c in candidate_ids if c in found], ocr_text

        monkeypatch.setattr(pipeline, "best_view", fake_view)
        monkeypatch.setattr(pipeline, "verify_candidates", fake_verify)
        monkeypatch.setattr(pipeline, "add_image_paths",
                            lambda ms: [m | {"image_path": f"images/{m['card_id']}.webp"} for m in ms])
        return calls

    return setup


@pytest.fixture
def photo():
    return Image.new("RGB", (300, 400), (200, 50, 50))


# --------------------------------------------------------------------------- input handling

def test_load_image_accepts_path_bytes_and_pil(tmp_path, photo):
    path = tmp_path / "card.png"
    photo.save(path)
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")

    for source in (path, str(path), buffer.getvalue(), photo.convert("L")):
        img = pipeline.load_image(source)
        assert img.mode == "RGB"
        assert img.size == photo.size


def test_crop_falls_back_to_full_photo_on_blank_image():
    blank = Image.new("RGB", (400, 300), (20, 20, 20))      # dark: the cropper finds nothing
    card, note, full_res = crop_card(blank)
    assert card.size == CARD_SIZE
    assert note == "full photo"
    assert full_res.size == blank.size                    # nothing found: OCR gets the whole photo


def test_crop_always_returns_rgb_card_size():
    photo = Image.new("RGB", (900, 1200), (230, 230, 230))
    card, _, _ = crop_card(photo)
    assert card.size == CARD_SIZE and card.mode == "RGB"


# --------------------------------------------------------------------------- decisions
def test_no_card_detected_falls_back_to_full_photo(fake, photo, monkeypatch):
    fake(candidates([0.9, 0.8]))
    monkeypatch.setattr(pipeline, "crop_card",
                        lambda p: (p.resize(pipeline.CARD_SIZE), "full photo", p))

    result = pipeline.identify(photo)

    assert result["crop"] == "full photo"
    assert result["status"] in {"match", "candidates"}

def test_low_score_is_not_found_and_skips_ocr(fake, photo):
    calls = fake(candidates([MIN_SCORE - 0.01, MIN_SCORE - 0.02]))

    result = pipeline.identify(photo)

    assert result["status"] == "not_found"
    assert result["matches"] == []
    assert calls["ocr"] == 0

def test_one_candidate_matched_is_moved_first_and_is_a_match(fake, photo):
    # CLIP ranks card-1 first, but OCR finds only card-3's collector number
    fake(candidates([0.90, 0.89, 0.88, 0.87, 0.86]), found=["card-3"], ocr_text="3/100")

    result = pipeline.identify(photo)

    assert result["status"] == "match"
    assert "OCR confirmed" in result["reason"]
    assert [m["card_id"] for m in result["matches"]] == ["card-3"]
    assert result["matches"][0]["rank"] == 1
    assert result["ocr"] == {"text": "3/100", "outcome": "one candidate matched"}


def test_several_matched_keeps_only_those_in_clip_order(fake, photo):
    # Two printings share the number OCR found; CLIP ranked them 4th and 2nd
    fake(candidates([0.90, 0.89, 0.88, 0.87, 0.86]), found=["card-4", "card-2"], ocr_text="4/102")

    result = pipeline.identify(photo)

    assert result["status"] == "candidates"
    assert [m["card_id"] for m in result["matches"]] == ["card-2", "card-4"]
    assert [m["rank"] for m in result["matches"]] == [1, 2]
    assert result["ocr"]["outcome"] == "several matched"


def test_no_match_with_clear_visual_margin_is_a_match(fake, photo):
    fake(candidates([0.90, 0.90 - CONFIDENT_MARGIN - 0.01, 0.80]), found=[], ocr_text="77/100")

    result = pipeline.identify(photo)

    assert result["status"] == "match"
    assert [m["card_id"] for m in result["matches"]] == ["card-1"]
    assert result["ocr"] == {"text": "77/100", "outcome": "no match"}


def test_no_match_with_small_visual_margin_gives_top_k_candidates(fake, photo):
    scores = [0.900, 0.899, 0.898, 0.897, 0.896, 0.895, 0.894, 0.893, 0.892, 0.891]
    fake(candidates(scores), found=[])

    result = pipeline.identify(photo)

    assert result["status"] == "candidates"
    assert [m["card_id"] for m in result["matches"]] == [f"card-{i}" for i in range(1, TOP_K + 1)]
    assert [m["rank"] for m in result["matches"]] == list(range(1, TOP_K + 1))
    assert result["ocr"]["outcome"] == "no match"


def test_result_has_agreed_fields(fake, photo):
    fake(candidates([0.95, 0.80]), flipped=True)

    result = pipeline.identify(photo)

    assert set(result) == RESULT_KEYS
    assert result["flipped"] is True
    assert set(result["timing_ms"]) == {"crop", "search", "ocr", "total"}
    for match in result["matches"]:
        assert set(match) == MATCH_KEYS


def is_jpeg_data_url(value):
    import base64
    prefix = "data:image/jpeg;base64,"
    return isinstance(value, str) and value.startswith(prefix) and \
        base64.b64decode(value[len(prefix):])[:3] == b"\xff\xd8\xff"     # JPEG magic bytes


def test_debug_true_returns_every_step(fake, photo, monkeypatch):
    monkeypatch.setattr(pipeline, "crop_card",                                         # cropper "worked"
                        lambda p, debug=False: (p.resize(CARD_SIZE), None, p, None) if debug
                        else (p.resize(CARD_SIZE), None, p))
    fake(candidates([0.90, 0.80, 0.70]), found=["card-2"], ocr_text="2/100")

    result = pipeline.identify(photo, debug=True)

    assert set(result) == RESULT_KEYS | {"debug"}
    d = result["debug"]
    assert set(d) == {"photo", "crop", "cropper", "views", "card", "clip_margin", "candidates", "ocr_strip"}
    for key in ("photo", "crop", "card"):
        assert is_jpeg_data_url(d[key]["thumb"]) and is_jpeg_data_url(d[key]["large"])
    assert len(d["views"]) == 1 and d["views"][0]["winner"] is True
    assert is_jpeg_data_url(d["views"][0]["image"]["thumb"])
    assert d["views"][0]["top1"] == {"card_id": "card-1", "name": "Card 1", "score": 0.90}
    assert d["clip_margin"] == pytest.approx(0.10)                     # before OCR moved card-2 first
    assert [c["card_id"] for c in d["candidates"]] == ["card-1", "card-2", "card-3"]
    assert is_jpeg_data_url(d["ocr_strip"]["image"])
    assert d["ocr_strip"]["found"] == ["card-2"]
    assert d["ocr_strip"]["outcome"] == "one candidate matched"
    assert result["matches"][0]["card_id"] == "card-2"                # the normal result is unchanged


def test_debug_false_has_no_debug_key(fake, photo):
    fake(candidates([0.90, 0.80, 0.70]))

    result = pipeline.identify(photo)

    assert "debug" not in result
    assert set(result) == RESULT_KEYS


# --------------------------------------------------------------------------- cropper

def box_iou(a, b):
    """Intersection over union of two (x, y, w, h) boxes."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / (a[2] * a[3] + b[2] * b[3] - ix * iy)


def chosen_box(img):
    import cv2
    from clarity.cropping.cropper import find_card
    _, box = find_card(cv2.imencode(".png", img)[1].tobytes(), return_box=True)
    return box


def draw_card(img, x, y, w, h, rng):
    """A card-shaped light rectangle with some texture inside, like a real card's art."""
    img[y:y + h, x:x + w] = (175, 175, 175)
    img[y + h // 10:y + h // 2, x + w // 10:x + w - w // 10] = rng.integers(90, 170, (h // 2 - h // 10, w - 2 * (w // 10), 3))


def test_cropper_prefers_the_card_over_a_larger_wider_table_region():
    import numpy as np
    rng = np.random.default_rng(0)
    img = np.full((900, 1600, 3), 30, np.uint8)
    img[100:800, 650:1550] = (120, 120, 120)               # big gray "table" area, wider than tall
    draw_card(img, 200, 200, 252, 352, rng)                # the card: 63 x 88 proportions
    assert box_iou(chosen_box(img), (200, 200, 252, 352)) >= 0.9


def test_cropper_prefers_the_card_over_a_smaller_gray_patch():
    import numpy as np
    rng = np.random.default_rng(1)
    img = np.full((800, 1000, 3), 25, np.uint8)
    draw_card(img, 150, 150, 315, 440, rng)                # the card
    img[200:420, 650:870] = (130, 130, 130)               # a smaller square gray patch
    assert box_iou(chosen_box(img), (150, 150, 315, 440)) >= 0.9


def test_cropper_finds_a_card_only_the_edge_source_can_see():
    import cv2
    import numpy as np
    img = np.full((800, 1000, 3), 15, np.uint8)            # dark background
    x, y, w, h = 300, 150, 315, 440
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (255, 255, 255), 12)   # white border
    img[y + 12:y + h - 12, x + 12:x + w - 12] = (230, 40, 40)                 # inside: outside 70-200
    from clarity.cropping.cropper import find_card
    _, _, steps = find_card(cv2.imencode(".png", img)[1].tobytes(), debug=True, return_box=True)
    assert not any(c["source"] == "gray" and c["score"] is not None for c in steps["candidates"])
    assert box_iou(chosen_box(img), (x, y, w, h)) >= 0.9


def test_find_card_debug_flag_keeps_the_crop_and_adds_steps():
    import cv2
    import numpy as np
    from clarity.cropping.cropper import find_card

    img = np.zeros((500, 600, 3), np.uint8)
    img[50:350, 100:300] = 128                          # a mid-gray "card", taller than wide
    data = cv2.imencode(".png", img)[1].tobytes()

    plain = find_card(data)
    crop, steps = find_card(data, debug=True)

    assert plain.shape == (825, 600, 3)
    assert np.array_equal(crop, plain)                   # debug=True doesn't change the crop
    assert set(steps) == {"blurred", "mask", "closed", "edges", "contours", "box", "candidates"}
    for key in ("blurred", "contours", "box"):
        assert steps[key].shape == img.shape
    assert steps["mask"].shape == steps["closed"].shape == steps["edges"].shape == img.shape[:2]
    kept = [c for c in steps["candidates"] if c["kept"]]
    assert len(kept) == 1
    assert box_iou((kept[0]["x"], kept[0]["y"], kept[0]["w"], kept[0]["h"]), (100, 50, 200, 300)) >= 0.95

    dark = cv2.imencode(".png", np.zeros((300, 300, 3), np.uint8))[1].tobytes()
    assert find_card(dark) is None
    crop, steps = find_card(dark, debug=True)
    assert crop is None and not any(c["kept"] for c in steps["candidates"])


def test_full_resolution_crop_matches_the_photo_inside_the_box():
    import numpy as np
    from clarity.cropping.cropper import find_card

    rng = np.random.default_rng(0)
    arr = np.zeros((900, 1200, 3), np.uint8)
    arr[120:820, 300:780] = rng.integers(90, 180, size=(700, 480, 3))   # textured mid-gray "card"
    photo = Image.fromarray(arr)
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")
    _, box = find_card(buffer.getvalue(), return_box=True)

    card, note, full_res = crop_card(photo)

    x, y, w, h = box
    assert note is None and card.size == CARD_SIZE
    assert full_res.size == (w, h)                                    # not resized
    assert np.array_equal(np.array(full_res), arr[y:y + h, x:x + w])  # same pixels as the box


def test_load_image_applies_exif_orientation(tmp_path):
    import numpy as np

    stored = Image.new("RGB", (40, 20), (0, 0, 255))
    stored.paste((255, 0, 0), (0, 0, 10, 20))          # red stripe on the left, as saved
    exif = stored.getexif()
    exif[0x0112] = 6                                    # Orientation: rotate 90 degrees clockwise to view
    buffer = io.BytesIO()
    stored.save(buffer, format="PNG", exif=exif)
    path = tmp_path / "sideways.png"
    path.write_bytes(buffer.getvalue())

    upright = stored.transpose(Image.Transpose.ROTATE_270)          # what a viewer shows
    for source in (buffer.getvalue(), path):
        img = pipeline.load_image(source)
        assert img.size == (20, 40)
        assert np.array_equal(np.array(img), np.array(upright))      # red stripe now on top

    assert pipeline.load_image(stored).size == (40, 20)             # PIL images are used as given


# --------------------------------------------------------------------------- verify_candidates

def test_bottom_strip_matches_old_3x_strip_for_600_wide_cards():
    import cv2
    import numpy as np

    def old_strip(card_image, fraction=0.10, scale=3):              # the previous implementation
        arr = np.array(card_image.convert("RGB"))
        strip = arr[int(arr.shape[0] * (1 - fraction)):, :]
        strip = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)

    rng = np.random.default_rng(1)
    card = Image.fromarray(rng.integers(0, 256, size=(825, 600, 3), dtype=np.uint8))
    assert np.array_equal(ocr.bottom_strip(card, fraction=0.10), old_strip(card))
    assert ocr.bottom_strip(Image.new("RGB", (2400, 3300)), fraction=0.10).shape == (round(330 * 0.75), 1800)  # shrunk, not 3x

needs_cards = pytest.mark.skipif(not CARDS.exists(), reason="needs data/cards.parquet")


@needs_cards
@pytest.mark.parametrize("pieces, expected", [
    (["2/106"], ["dp4-2"]),                    # Cresselia 2/106, not dp5-2 (2/100)
    (["CRESSELIA", "2 / 106"], ["dp4-2"]),     # spaces around the slash, extra text piece
    (["12/106"], []),                          # a longer number must not match 2/106
])
def test_verify_candidates_matches_whole_numbers(monkeypatch, pieces, expected):
    monkeypatch.setattr(ocr, "ocr_texts", lambda card_image: pieces)

    found, text = ocr.verify_candidates(None, ["dp4-2", "dp5-2"])

    assert found == expected
    assert isinstance(text, str)


# --------------------------------------------------------------------------- end to end

needs_model = pytest.mark.skipif(
    not FAISS_FILE.exists() or not torch.cuda.is_available(),
    reason="needs data/index (python -m clarity.embedding.build_index) and a CUDA GPU",
)


def match_ids(result):
    return [m["card_id"] for m in result["matches"]]


@needs_model
@pytest.mark.parametrize("card_id, path", [
    ("base1-4", "images/base1/base1-4.webp"),            # Base Set Charizard, many reprints
    ("sv03.5-146", "images/sv03.5/sv03.5-146.webp"),     # Scarlet & Violet, zero-padded id
    ("swsh12-139", "images/swsh12/swsh12-139.webp"),     # Sword & Shield
])
def test_reference_card_finds_itself(card_id, path):
    result = pipeline.identify(DATA / path)

    assert result["status"] in {"match", "candidates"}
    assert result["matches"][0]["card_id"] == card_id
    assert result["flipped"] is False
    for match in result["matches"]:
        assert set(match) == MATCH_KEYS
        assert (DATA / match["image_path"]).exists()


@needs_model
def test_bytes_input_gives_same_answer_as_path():
    path = DATA / "images/sv03.5/sv03.5-146.webp"
    from_path = pipeline.identify(path)
    from_bytes = pipeline.identify(path.read_bytes())

    assert match_ids(from_bytes) == match_ids(from_path)
    assert from_bytes["status"] == from_path["status"]


@needs_model
def test_upside_down_card_is_turned_and_found():
    card = Image.open(DATA / "images/sv03.5/sv03.5-146.webp").rotate(180)

    result = pipeline.identify(card)

    assert result["flipped"] is True
    assert result["matches"][0]["card_id"] == "sv03.5-146"


@needs_model
def test_blank_image_is_not_a_confident_match():
    result = pipeline.identify(Image.new("RGB", CARD_SIZE, (120, 120, 120)))

    assert result["status"] != "match"


# Real photos: TCG-AR crops (French cards, cut out from hand-labelled corners) that the
# current system identifies correctly. A regression check, not an accuracy measure;
# see notebooks/eval_tcgar.ipynb for accuracy. Replace with test_photos/ once it has photos.
TCGAR_CASES = [
    ("crops/17_13.png", "swsh1-163", False),
    ("crops/44_13.png", "ex13-85", False),
    ("crops/39_12.png", "sm12-190", False),
    ("crops_unrotated/8_16.png", "sm11-181", True),      # upside down in the photo
]


@needs_model
@pytest.mark.skipif(not (TCGAR_DIR / "crops").exists(), reason="run notebooks/eval_tcgar.ipynb first")
@pytest.mark.parametrize("crop, card_id, upside_down", TCGAR_CASES)
def test_tcgar_photo_is_identified(crop, card_id, upside_down):
    result = pipeline.identify(TCGAR_DIR / crop)

    assert result["status"] != "not_found"
    assert card_id in match_ids(result)
    assert result["flipped"] is upside_down
