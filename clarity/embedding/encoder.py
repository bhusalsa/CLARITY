import torch
from PIL import Image

from clarity.embedding.clip_model import get_clip


# for single image
def embed_image(image_path):
    # """Return an L2-normalized CLIP embedding of shape [1, 768] for an image file."""
    # model, processor = get_clip()

    # img = Image.open(image_path).convert("RGB")
    # inputs = processor(images=img, return_tensors="pt").to(model.device)

    # with torch.inference_mode():
    #     # In transformers 5.x this returns an output object; the projected
    #     # 768-d embedding is in pooler_output.
    #     embedding = model.get_image_features(**inputs).pooler_output

    # return embedding / embedding.norm(dim=-1, keepdim=True)
    return embed_images([image_path])

# for image batches
def embed_images(image_paths):
    """Return an L2-normalized CLIP embedding of shape [N, 768], where N is the number of paths."""
    model, processor = get_clip()

    images = []

    for path in image_paths:
        images.append(Image.open(path).convert("RGB"))
    
    inputs = processor(images=images, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        # In transformers 5.x this returns an output object; the projected
        # 768-d embedding is in pooler_output.
        embedding = model.get_image_features(**inputs).pooler_output

    return embedding / embedding.norm(dim=-1, keepdim=True)