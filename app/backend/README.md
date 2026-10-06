# app/backend/

A small API server that wraps the CLARITY pipeline so the frontend can send it a photo. **Shared** by Samipya and Tiernan.

## Suggested files

| File | What it would do |
|---|---|
| `main.py` | One identify endpoint: accept an uploaded photo, run `clarity/pipeline.py`, and return the top five matches or "no card found" as JSON. |
