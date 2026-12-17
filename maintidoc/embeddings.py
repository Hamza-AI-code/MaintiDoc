from functools import lru_cache

from PIL import Image
from sentence_transformers import SentenceTransformer
import torch
from transformers import CLIPModel, CLIPProcessor

from .config import get_settings


@lru_cache
def get_text_encoder() -> SentenceTransformer:
    settings = get_settings()
    return SentenceTransformer(settings.text_embedding_model)


@lru_cache
def get_clip_encoder() -> SentenceTransformer:
    settings = get_settings()
    return SentenceTransformer(settings.clip_model)


@lru_cache
def get_clip_vision_encoder():
    settings = get_settings()
    try:
        processor = CLIPProcessor.from_pretrained(settings.clip_model)
        model = CLIPModel.from_pretrained(settings.clip_model)
    except Exception:
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return processor, model


def encode_text(text: str) -> list[float]:
    encoder = get_text_encoder()
    prefixed = f"passage: {text.strip()}" if text.strip() else "passage:"
    return encoder.encode(prefixed, normalize_embeddings=True).tolist()


def encode_query(query: str) -> list[float]:
    encoder = get_text_encoder()
    return encoder.encode(f"query: {query.strip()}", normalize_embeddings=True).tolist()


def encode_image(image_path: str) -> list[float]:
    processor, model = get_clip_vision_encoder()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
        features = features / features.norm(p=2, dim=-1, keepdim=True)
    return features[0].cpu().tolist()


def encode_clip_query(query: str) -> list[float]:
    processor, model = get_clip_vision_encoder()
    inputs = processor(text=[query], return_tensors="pt", padding=True)
    with torch.no_grad():
        features = model.get_text_features(**inputs)
        features = features / features.norm(p=2, dim=-1, keepdim=True)
    return features[0].cpu().tolist()

