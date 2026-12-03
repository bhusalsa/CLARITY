# app/frontend/

The web page for CLARITY, served by `app/backend/app.py`. **Owner: Tiernan.** Plain HTML, CSS and JavaScript in `templates/index.html`, with no frameworks.

## What the page shows

- **Upload:** choose a PNG, JPEG or WebP photo and press Identify.
- **Answer:** the status ("Match found", "Closest matches" or "No card found"), the reason, and the matched cards with their reference images, names, sets, ids and scores.
- **Behind the scenes:** a panel below the answer that shows each step for that photo. It can be hidden with its Hide / Show button.
  1. **Cropper, step by step:** the uploaded photo, the blurred image, the gray mask, the closed mask, the edge map, every candidate with its score, the chosen box and the crop, plus a table of the candidates' scores.
  2. **Views searched:** each view (cropper and full photo, upright and turned 180 degrees) with its top-1 card and score; the chosen view is highlighted.
  3. **Top matches:** CLIP's 10 candidates before OCR, with their scores and CLIP's margin.
  4. **OCR check:** the full-resolution image OCR used and its size, the strip it read, the text found, which candidates' numbers were found, and the outcome.
  5. **Decision:** the final status and reason, and the time for each step.

Every image on the page opens full size in an overlay when clicked; click anywhere, press Esc or use the close button to close it.
