# tests/

Automated tests, run with `python -m pytest tests/`. **Shared**: each owner writes the tests for their half, and both maintain the end-to-end test.

## Suggested files

| File | What it would do |
|---|---|
| `test_cropping.py` | Test the cropping half: the output is 600x825 RGB and upright, and a photo with no card returns "no card found". |
| `test_embedding.py` | Test the embedding half: a reference card image finds itself as the top match, and results have the agreed fields. |
| `test_pipeline.py` | Test the whole pipeline end to end on a few labelled photos. |

`test_data.py` already exists and checks that the data pulled by `scripts/pull_tcgdex.py` loads correctly.
