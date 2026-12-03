# app/backend/

The Flask server for the CLARITY web app. **Owner: Tiernan.**

## `app.py`

```bash
python -m app.backend.app
```

Run it from the repository root. It loads CLIP, the index and OCR first (`warm_up()`), so the first upload is not slow, then serves the page at http://127.0.0.1:5000.

| Route | What it does |
|---|---|
| `GET /` | The upload page, `app/frontend/templates/index.html` |
| `POST /api/upload` | Takes a photo in the form field `file` (PNG, JPEG or WebP) and returns `identify(..., debug=True)` as JSON: the answer plus the data for the "Behind the scenes" panel |
| `GET /card-image/<path>` | Serves a reference image from `data/images/`, for the matched cards |

Responses from `/api/upload`:

- **200:** the result (`status`, `reason`, `matches`, `ocr`, `flipped`, `timing_ms`, `crop`, `debug`). See `clarity/README.md`.
- **400:** no file, an unsupported file type, or a file that cannot be read as an image.
- **500:** an unexpected error while identifying the card. It is logged on the server.
