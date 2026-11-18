import os
from functools import lru_cache

from dotenv import load_dotenv
from transformers import CLIPModel, CLIPProcessor

from clarity.config import CLIP_INPUT_SIZE, CLIP_MODEL, DEVICE, ENV_PATH


@lru_cache(maxsize=1)
def get_clip():
    """Return the shared (model, processor), loading them on the first call only."""
    load_dotenv(ENV_PATH)
    token = os.environ.get("HF_TOKEN")

    model = CLIPModel.from_pretrained(CLIP_MODEL, token=token).to(DEVICE)
    model.eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL, token=token)
    # all of the scans are squashed into a sqare of size 336 (width) 
    # instead of the default central cropping of CLIP image Processing
    processor.image_processor.do_center_crop = False
    processor.image_processor.size = {"height": CLIP_INPUT_SIZE, "width": CLIP_INPUT_SIZE}
    return model, processor
