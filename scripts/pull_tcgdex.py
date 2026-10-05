"""Resumable pull of TCGdex card metadata and images for CLARITY.

Stages (each skipped when its output already exists / is complete):
  1. series + sets            -> raw/series.json, raw/sets.json, raw/set_series_map.json
  2. card list (/cards)       -> raw/cards_list.json
  3. filter (tcgp, no image)  -> in memory, counts logged
  4. card details             -> raw/cards_detail.jsonl  (one raw /cards/{id} response per line)
  5. images (high.webp)       -> images/{set_id}/{card_file}.webp
     (falls back to high.png converted to webp; recorded in raw/image_fallbacks.jsonl)
  6. slim table               -> cards.parquet, cards.csv

Usage:
  python scripts/pull_tcgdex.py --sets sv03.5     # one set
  python scripts/pull_tcgdex.py                   # everything
From a notebook:
  import sys; sys.path.append("scripts"); import pull_tcgdex as pt
  summary = pt.run(sets=["sv03.5"])
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from PIL import Image
from tqdm.auto import tqdm

# --------------------------------------------------------------------------- settings
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CLARITY_DATA_DIR", PROJECT_ROOT / "data"))

BASE_URL = "https://api.tcgdex.net/v2/en"
IMAGE_QUALITY = "high"
IMAGE_EXT = "webp"
FALLBACK_EXT = "png"
IMAGE_SIZE = (600, 825)  # TCGdex "high" quality
WEBP_QUALITY = 90
EXCLUDED_SERIES = {"tcgp"}  # Pokemon TCG Pocket is digital-only
MAX_WORKERS = 8
MAX_REQUESTS_PER_SEC = 20  # shared across all threads and stages
TIMEOUT = (10, 30)  # (connect, read) seconds
MAX_RETRIES = 5
BACKOFF_BASE = 1.0  # seconds; doubled each attempt
THROTTLE_BACKOFF_BASE = 5.0  # used instead on 429 / 5xx
USER_AGENT = "CLARITY-data-pull/1.0 (student project)"

log = logging.getLogger("pull_tcgdex")


def paths(data_dir: Path | None = None) -> dict[str, Path]:
    d = Path(data_dir or DATA_DIR)
    raw = d / "raw"
    return {
        "data": d,
        "raw": raw,
        "series": raw / "series.json",
        "sets": raw / "sets.json",
        "set_series_map": raw / "set_series_map.json",
        "cards_list": raw / "cards_list.json",
        "details": raw / "cards_detail.jsonl",
        "images": d / "images",
        "fallbacks": raw / "image_fallbacks.jsonl",
        "failures": d / "failures.jsonl",
        "parquet": d / "cards.parquet",
        "csv": d / "cards.csv",
    }


# --------------------------------------------------------------------------- http
_local = threading.local()
_pause_lock = threading.Lock()
_pause_until = 0.0  # shared cool-down so all workers back off after a 429/5xx
_rate_lock = threading.Lock()
_next_slot = 0.0  # earliest time the next request may start


class FatalHTTPError(Exception):
    """Non-retryable response (e.g. 404)."""

    def __init__(self, status: int, url: str):
        super().__init__(f"HTTP {status} for {url}")
        self.status = status


def _rate_limit() -> None:
    """Space request starts at least 1/MAX_REQUESTS_PER_SEC apart, across all threads."""
    global _next_slot
    with _rate_lock:
        now = time.monotonic()
        start = max(now, _next_slot)
        _next_slot = start + 1.0 / MAX_REQUESTS_PER_SEC
    if start > now:
        time.sleep(start - now)


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        s = requests.Session()
        s.headers["User-Agent"] = USER_AGENT
        _local.session = s
    return _local.session


def _wait_for_pause() -> None:
    delay = _pause_until - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def _set_pause(seconds: float) -> None:
    global _pause_until
    with _pause_lock:
        _pause_until = max(_pause_until, time.monotonic() + seconds)


def http_get(url: str, *, stream: bool = False) -> requests.Response:
    """GET with timeouts and exponential backoff; longer, shared backoff on 429/5xx."""
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        _wait_for_pause()
        _rate_limit()
        try:
            r = _session().get(url, timeout=TIMEOUT, stream=stream)
        except requests.RequestException as e:
            last_err = e
            time.sleep(BACKOFF_BASE * 2**attempt + random.uniform(0, 0.5))
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 429 or r.status_code >= 500:
            retry_after = r.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else THROTTLE_BACKOFF_BASE * 2**attempt
            _set_pause(delay)
            last_err = requests.HTTPError(f"HTTP {r.status_code} for {url}")
            r.close()
            continue
        r.close()
        raise FatalHTTPError(r.status_code, url)
    raise last_err or RuntimeError(f"failed: {url}")


def get_json(url: str):
    return http_get(url).json()


def card_url(card_id: str) -> str:
    # Ids can contain "?", "!" and even a literal "%3F", so encode everything.
    return f"{BASE_URL}/cards/{quote(card_id, safe='')}"


# --------------------------------------------------------------------------- helpers
def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def set_id_of(card: dict) -> str:
    """Card ids are always '{set_id}-{localId}' (checked against all 23,736 cards)."""
    return card["id"][: -(len(card["localId"]) + 1)]


def image_path(p: dict, set_id: str, card_id: str) -> Path:
    # Keep filenames filesystem-safe (e.g. 'exu-!' -> 'exu-%21').
    return p["images"] / set_id / f"{quote(card_id, safe='-._')}.{IMAGE_EXT}"


def read_detail_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue  # e.g. truncated last line after a crash; that card is re-pulled
    return ids


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


class Failures:
    """failures.jsonl holds currently-outstanding failures. Entries for ids being retried
    are cleared at the start of a stage and re-added only if they fail again."""

    def __init__(self, path: Path):
        self.path = path
        self.items: dict[tuple[str, str], dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.items[(rec["stage"], rec["id"])] = rec
                except (json.JSONDecodeError, KeyError):
                    pass

    def clear(self, stage: str, ids) -> None:
        for i in ids:
            self.items.pop((stage, i), None)

    def add(self, stage: str, card_id: str, err: Exception) -> None:
        self.items[(stage, card_id)] = {
            "id": card_id, "stage": stage, "error": f"{type(err).__name__}: {err}",
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    def count(self, stage: str | None = None) -> int:
        return sum(1 for (s, _) in self.items if stage is None or s == stage)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".jsonl.part")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in self.items.values()), encoding="utf-8")
        os.replace(tmp, self.path)


# --------------------------------------------------------------------------- stages
def stage_series_and_sets(p: dict) -> dict[str, str]:
    if p["set_series_map"].exists() and p["sets"].exists() and p["series"].exists():
        log.info("[1] series/sets: exists, skipping")
        return _read_json(p["set_series_map"])
    series = get_json(f"{BASE_URL}/series")
    sets = get_json(f"{BASE_URL}/sets")
    # Neither /sets nor /cards/{id} includes the series, so walk /series/{id}.
    mapping: dict[str, str] = {}
    for s in tqdm(series, desc="[1] series"):
        for st in get_json(f"{BASE_URL}/series/{quote(s['id'], safe='')}").get("sets", []):
            mapping[st["id"]] = s["id"]
    missing = {s["id"] for s in sets} - mapping.keys()
    if missing:
        log.warning("[1] %d sets have no series: %s", len(missing), sorted(missing))
    _write_json(p["series"], series)
    _write_json(p["sets"], sets)
    _write_json(p["set_series_map"], mapping)
    log.info("[1] series/sets: %d series, %d sets", len(series), len(sets))
    return mapping


def stage_card_list(p: dict) -> list[dict]:
    if p["cards_list"].exists():
        log.info("[2] card list: exists, skipping")
        return _read_json(p["cards_list"])
    cards = get_json(f"{BASE_URL}/cards")
    _write_json(p["cards_list"], cards)
    log.info("[2] card list: pulled %d cards", len(cards))
    return cards


def stage_filter(cards: list[dict], set_series: dict[str, str]) -> tuple[list[dict], dict]:
    kept, dropped = [], {"tcgp_series": 0, "no_image": 0, "unknown_set": 0}
    for c in cards:
        series = set_series.get(set_id_of(c))
        if series is None:
            dropped["unknown_set"] += 1
        elif series in EXCLUDED_SERIES:
            dropped["tcgp_series"] += 1
        elif not (c.get("image") or "").strip():
            dropped["no_image"] += 1
        else:
            kept.append(c)
    log.info("[3] filter: %d listed -> %d kept; dropped %s", len(cards), len(kept), dropped)
    return kept, dropped


def stage_details(p: dict, cards: list[dict], fails: Failures) -> int:
    done = read_detail_ids(p["details"])
    todo = [c["id"] for c in cards if c["id"] not in done]
    fails.clear("details", todo)
    if not todo:
        log.info("[4] details: all %d present, skipping", len(cards))
        return 0
    p["details"].parent.mkdir(parents=True, exist_ok=True)
    ok = 0
    # Only the main thread writes, so lines never interleave.
    with p["details"].open("a", encoding="utf-8") as out, ThreadPoolExecutor(MAX_WORKERS) as pool:
        futs = {pool.submit(get_json, card_url(cid)): cid for cid in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="[4] details"):
            cid = futs[fut]
            try:
                data = fut.result()
                if data.get("id") != cid:
                    raise ValueError(f"response id {data.get('id')!r} != {cid!r}")
                out.write(json.dumps(data, ensure_ascii=False) + "\n")
                out.flush()
                ok += 1
            except Exception as e:  # noqa: BLE001 - every failure is logged, not raised
                fails.add("details", cid, e)
    fails.save()
    log.info("[4] details: pulled %d, failed %d", ok, fails.count("details"))
    return ok


def _fetch_to(url: str, path: Path) -> None:
    with http_get(url, stream=True) as r, path.open("wb") as f:
        for chunk in r.iter_content(64 * 1024):
            f.write(chunk)


def _download_image(base_url: str, dest: Path) -> str:
    """Download {base}/high.webp to dest; on 404 convert {base}/high.png instead.
    Returns "webp" or "png_fallback"."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp_png = dest.with_name(dest.name + ".png.part")
    try:
        try:
            _fetch_to(f"{base_url}/{IMAGE_QUALITY}.{IMAGE_EXT}", tmp)
            source = "webp"
        except FatalHTTPError as e:
            if e.status != 404:
                raise
            try:
                _fetch_to(f"{base_url}/{IMAGE_QUALITY}.{FALLBACK_EXT}", tmp_png)
            except FatalHTTPError as e2:
                if e2.status == 404:
                    raise FileNotFoundError(f"no {IMAGE_EXT} or {FALLBACK_EXT} at {base_url}") from e2
                raise
            with Image.open(tmp_png) as im:
                im = im.convert("RGBA")  # keep the transparent background like the webp files
                if im.size != IMAGE_SIZE:
                    im = im.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
                im.save(tmp, "WEBP", quality=WEBP_QUALITY, method=6)
            source = "png_fallback"
        with Image.open(tmp) as im:
            im.verify()
        os.replace(tmp, dest)
        return source
    finally:
        tmp.unlink(missing_ok=True)
        tmp_png.unlink(missing_ok=True)


def read_fallback_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def stage_images(p: dict, cards: list[dict], fails: Failures) -> int:
    jobs = []
    for c in cards:
        dest = image_path(p, set_id_of(c), c["id"])
        if not dest.exists():
            jobs.append((c["id"], c["image"], dest))
    fails.clear("image", [j[0] for j in jobs])
    if not jobs:
        log.info("[5] images: all %d on disk, skipping", len(cards))
        return 0
    ok = n_fallback = 0
    with p["fallbacks"].open("a", encoding="utf-8") as fb, ThreadPoolExecutor(MAX_WORKERS) as pool:
        futs = {pool.submit(_download_image, url, dest): cid for cid, url, dest in jobs}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="[5] images"):
            cid = futs[fut]
            try:
                if fut.result() == "png_fallback":
                    fb.write(json.dumps({"id": cid}) + "\n")
                    fb.flush()
                    n_fallback += 1
                ok += 1
            except Exception as e:  # noqa: BLE001
                fails.add("image", cid, e)
    fails.save()
    log.info("[5] images: downloaded %d (%d png fallback), failed %d", ok, n_fallback, fails.count("image"))
    return ok


def stage_table(p: dict, set_series: dict[str, str]) -> pd.DataFrame:
    """Rebuilt from the full JSONL every run (cheap), so it always reflects all pulled cards."""
    records: dict[str, dict] = {}
    with p["details"].open(encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[d["id"]] = d  # last write wins
    fallback_ids = read_fallback_ids(p["fallbacks"])
    rows = []
    for d in records.values():
        s = d.get("set") or {}
        set_id = s.get("id") or set_id_of(d)
        img = image_path(p, set_id, d["id"])
        v = d.get("variants") or {}
        rows.append({
            "id": d["id"],
            "name": d.get("name"),
            "localId": d.get("localId"),
            "set_id": set_id,
            "set_name": s.get("name"),
            "series_id": set_series.get(set_id),
            "set_card_count_official": (s.get("cardCount") or {}).get("official"),
            "category": d.get("category"),
            "rarity": d.get("rarity"),
            "variant_firstEdition": v.get("firstEdition"),
            "variant_holo": v.get("holo"),
            "variant_normal": v.get("normal"),
            "variant_reverse": v.get("reverse"),
            "variant_wPromo": v.get("wPromo"),
            "hp": d.get("hp"),
            "types": d.get("types"),
            "stage": d.get("stage"),
            "illustrator": d.get("illustrator"),
            "dexId": d.get("dexId"),
            "image_url": f"{d['image']}/{IMAGE_QUALITY}.{IMAGE_EXT}" if d.get("image") else None,
            # Relative to DATA_DIR so the data folder can move between machines.
            "local_image_path": img.relative_to(p["data"]).as_posix() if img.exists() else None,
            "image_source": ("png_fallback" if d["id"] in fallback_ids else "webp") if img.exists() else None,
        })
    df = pd.DataFrame(rows).sort_values(["series_id", "set_id", "id"], ignore_index=True)
    df["hp"] = pd.to_numeric(df["hp"], errors="coerce").astype("Int64")
    for col in [c for c in df if c.startswith("variant_")]:
        df[col] = df[col].astype("boolean")
    df.to_parquet(p["parquet"], index=False)
    csv = df.copy()
    for col in ("types", "dexId"):  # lists -> "Grass|Water" for CSV
        csv[col] = csv[col].map(lambda x: "|".join(map(str, x)) if isinstance(x, list) else None)
    csv.to_csv(p["csv"], index=False)
    log.info("[6] table: %d rows -> %s, %s", len(df), p["parquet"].name, p["csv"].name)
    return df


# --------------------------------------------------------------------------- driver
def run(sets: list[str] | None = None, data_dir: Path | None = None) -> dict:
    """Run all stages. `sets` limits stages 4-6 work to those set ids (stages 1-3 are global)."""
    p = paths(data_dir)
    p["raw"].mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    set_series = stage_series_and_sets(p)
    cards = stage_card_list(p)
    kept, dropped = stage_filter(cards, set_series)
    n_kept = len(kept)
    if sets:
        unknown = set(sets) - set(set_series)
        if unknown:
            raise ValueError(f"unknown set ids: {sorted(unknown)}")
        kept = [c for c in kept if set_id_of(c) in set(sets)]
        log.info("[3] restricted to sets %s: %d cards", sets, len(kept))

    fails = Failures(p["failures"])
    stage_details(p, kept, fails)
    stage_images(p, kept, fails)
    df = stage_table(p, set_series)

    kept_ids = {c["id"] for c in kept}
    detail_ids = read_detail_ids(p["details"])
    images_on_disk = sum(image_path(p, set_id_of(c), c["id"]).exists() for c in kept)
    summary = {
        "cards_listed": len(cards),
        "cards_kept": n_kept,
        "dropped": dropped,
        "scope": sets or "all",
        "cards_in_scope": len(kept),
        "details_pulled_in_scope": len(kept_ids & detail_ids),
        "details_pulled_total": len(detail_ids),
        "images_on_disk_in_scope": images_on_disk,
        "images_png_fallback": int((df["image_source"] == "png_fallback").sum()),
        "table_rows": len(df),
        "failures": {"details": fails.count("details"), "image": fails.count("image")},
        "no_image_any_format": sorted(i for (s, i) in fails.items if s == "image"),
        "disk": {
            "raw": fmt_bytes(dir_size(p["raw"])),
            "images": fmt_bytes(dir_size(p["images"])),
            "total": fmt_bytes(dir_size(p["data"])),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"{k:>26}: {v}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", help="only pull these set ids (e.g. sv03.5)")
    ap.add_argument("--data-dir", type=Path, help=f"default: {DATA_DIR}")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    run(sets=args.sets, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
