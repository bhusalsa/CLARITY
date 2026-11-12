import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-large-patch14-336"
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


@lru_cache(maxsize=1)
def get_clip():
    """Return the shared (model, processor), loading them on the first call only."""
    load_dotenv(ENV_PATH)
    token = os.environ.get("HF_TOKEN")

    model = CLIPModel.from_pretrained(MODEL_NAME, token=token).to("cuda")
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME, token=token)
    # all of the scans are squashed into a sqare of size 336 (width) 
    # instead of the default central cropping of CLIP image Processing
    processor.image_processor.do_center_crop = False
    processor.image_processor.size = {"height": 336, "width": 336}
    return model, processor
