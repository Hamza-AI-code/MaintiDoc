from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .config import settings
from .database import replace_visual_records, search_visual_records


def _device() -> str:
    if settings.device.lower() == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def load_clip() -> tuple[Any, Any, str]:
    """Load aligned image/text encoders once. The text encoder supports French."""
    from sentence_transformers import SentenceTransformer

    device = _device()
    image_model = SentenceTransformer(settings.clip_image_model, device=device)
    text_model = SentenceTransformer(settings.clip_text_model, device=device)
    return image_model, text_model, device


@lru_cache(maxsize=1)
def load_blip() -> tuple[Any, Any, Any]:
    """Load BLIP only when image captions are requested."""
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = _device()
    processor = BlipProcessor.from_pretrained(settings.blip_caption_model)
    model = BlipForConditionalGeneration.from_pretrained(settings.blip_caption_model).to(device)
    model.eval()
    return model, processor, device


def clip_image_embedding(image: Image.Image | str | Path) -> list[float]:
    image_model, _text_model, _device_name = load_clip()
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")
    embedding = image_model.encode(
        [image], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )[0]
    return np.asarray(embedding, dtype=np.float32).tolist()


def clip_text_embedding(text: str) -> list[float]:
    _image_model, text_model, _device_name = load_clip()
    embedding = text_model.encode(
        [text[:1000]], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )[0]
    return np.asarray(embedding, dtype=np.float32).tolist()


def caption_image(image: Image.Image | str | Path) -> str:
    model, processor, device = load_blip()
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=48)
    caption = processor.decode(output[0], skip_special_tokens=True).strip()
    return caption or "Image technique extraite du document."


def index_visuals(document_id: str, visual_items: list[dict[str, Any]], use_blip: bool = False) -> list[dict[str, Any]]:
    """Create CLIP vectors and store them with image metadata in PostgreSQL."""
    # Fail early if the model cannot be loaded, rather than silently creating
    # a document index with no searchable visual vectors.
    load_clip()
    if use_blip:
        load_blip()

    records: list[dict[str, Any]] = []
    limit = settings.max_images_per_document

    for item in visual_items[:limit]:
        image_path = Path(item["file_path"])
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                if use_blip:
                    caption = caption_image(image)
                else:
                    caption = (
                        f"Page {item['page_number']} du document. "
                        "Illustration, schéma, tableau ou contenu visuel extrait du PDF."
                    )
                embedding = clip_image_embedding(image)
            visual_id = f"{document_id}_{item['page_number']}_{len(records)}"
            records.append(
                {
                    "visual_id": visual_id,
                    "file_path": str(image_path.resolve()),
                    "page_number": item["page_number"],
                    "caption": caption,
                    "visual_kind": item.get("visual_kind", "page_snapshot"),
                    "metadata": item.get("metadata", {}),
                    "embedding": embedding,
                }
            )
        except Exception as exc:
            # Continue indexing the rest of the PDF if one image cannot be processed.
            records.append(
                {
                    "visual_id": f"{document_id}_{item['page_number']}_{len(records)}",
                    "file_path": str(image_path.resolve()),
                    "page_number": item["page_number"],
                    "caption": f"Visuel de la page {item['page_number']} (embedding indisponible : {type(exc).__name__}).",
                    "visual_kind": item.get("visual_kind", "page_snapshot"),
                    "metadata": {**item.get("metadata", {}), "embedding_error": str(exc)[:180]},
                    "embedding": None,
                }
            )

    valid_records = [record for record in records if record["embedding"] is not None]
    replace_visual_records(document_id, valid_records)
    # Return caption metadata so the descriptions can also be added to LlamaIndex.
    return [
        {key: record[key] for key in ("visual_id", "file_path", "page_number", "caption", "visual_kind", "metadata")}
        for record in valid_records
    ]


def search_visuals_by_text(document_id: str, query: str, limit: int = 5) -> list[dict[str, Any]]:
    return search_visual_records(document_id, clip_text_embedding(query), limit=limit)


def search_visuals_by_image(document_id: str, image: Image.Image, limit: int = 5) -> list[dict[str, Any]]:
    return search_visual_records(document_id, clip_image_embedding(image), limit=limit)
