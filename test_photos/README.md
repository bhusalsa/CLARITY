# test_photos/

Real photos of Pokémon cards, used by `clarity/evaluation/` to measure how well CLARITY works. **Shared** by Samipya and Tiernan.

**Status: not started.** No photos or `labels.csv` have been added yet. Until then, the evaluations use the TCG-AR real test set and the synthetic set (see the top-level README). The plan below still applies.

**The photos themselves are not in Git.** They live in the team's shared Drive folder; download them into this folder to run an evaluation. `.jpg`, `.jpeg`, `.png` and `.heic` files here are ignored by Git. **`labels.csv` will be tracked**, and it will be the official record of which card each photo shows.

## Naming photos

Use `{card_id}_{photographer}_{number}.jpg`, for example `sv03.5-001_samipya_01.jpg`:

- `card_id` is the TCGdex card id (the `id` column in `data/cards.parquet`).
- `photographer` is the first name of whoever took the photo, in lowercase.
- `number` counts photos of the same card by the same person, starting at `01`.

**Card ids with special characters.** A few ids contain characters such as `?`, `!` or `%` that are unsafe in file names. In the file name, write the id in the same encoded form used for the image files under `data/images` (Python's `urllib.parse.quote(card_id, safe="-._")`). For example, the card with id `exu-!` becomes `exu-%21_samipya_01.jpg`, and the card whose id is literally `exu-%3F` becomes `exu-%253F_samipya_01.jpg`. In `labels.csv`, the `card_id` column always holds the real, unencoded id (`exu-!`, `exu-%3F`) exactly as it appears in `data/cards.parquet`. Most ids, like `sv03.5-001`, are the same in both forms.

## Recording the correct card

Add one row to `labels.csv` for every photo. Look up the card's id in `data/cards.parquet` by name and set, and check the card number printed on the card against `localId`.

## Suggested `labels.csv` layout

| Column | Description | Example |
|---|---|---|
| `filename` | Photo file name in this folder | `sv03.5-001_samipya_01.jpg` |
| `card_id` | Correct TCGdex card id | `sv03.5-001` |
| `photographer` | Who took the photo | `samipya` |
| `notes` | Anything unusual: lighting, angle, sleeve, glare, background | `in sleeve, some glare` |

```csv
filename,card_id,photographer,notes
sv03.5-001_samipya_01.jpg,sv03.5-001,samipya,"in sleeve, some glare"
```
