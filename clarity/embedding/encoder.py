import torch
from PIL import Image

from clarity.embedding.clip_model import get_clip


def embed_pil_images(images):
    """Return L2-normalized CLIP embeddings of shape [N, 768] for a list of PIL images."""
    model, processor = get_clip()
    images = [img.convert("RGB") for img in images]
    inputs = processor(images=images, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        # In transformers 5.x this returns an output object; the projected
        # 768-d embedding is in pooler_output.
        embedding = model.get_image_features(**inputs).pooler_output

    return embedding / embedding.norm(dim=-1, keepdim=True)


def embed_images(image_paths):
    """Return L2-normalized CLIP embeddings of shape [N, 768] for a list of image paths."""
    return embed_pil_images([Image.open(path) for path in image_paths])


def embed_image(image_path):
    """Return an L2-normalized CLIP embedding of shape [1, 768] for one image path."""
    return embed_images([image_path])