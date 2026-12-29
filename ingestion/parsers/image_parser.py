"""
Vision LLM-based image parser for document ingestion.

Converts images (.png, .jpg, .jpeg, .webp, .gif, .bmp, .tiff) into structured
Markdown text (transcribed text, Markdown tables, diagram/chart descriptions)
suitable for chunking and hybrid retrieval.
"""

import io
import mimetypes
from typing import Optional

from config.settings import global_config
from llm_gateway.gemini_client import GeminiClient
from llm_gateway.local_client import LocalClient
from llm_gateway.openai_client import OpenAIClient
from llm_gateway.router import LLMGateway, ProviderName
from rag_graph.prompts import PromptRegistry, prompt_registry as default_prompt_registry
from retrieval.models import ParsedDocument, RawDocument, VisionRequest
from shared.logger_util import get_logger

logger = get_logger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}

EXT_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
}


def _resolve_mime_type(doc: RawDocument) -> str:
    mime_type = doc.metadata.get("mime_type")
    if mime_type and mime_type.startswith("image/"):
        return mime_type

    ext = doc.metadata.get("ext", "").lower()
    if ext in EXT_TO_MIME:
        return EXT_TO_MIME[ext]

    guessed, _ = mimetypes.guess_type(doc.uri)
    if guessed and guessed.startswith("image/"):
        return guessed

    return "image/png"


def _extract_dimensions(image_bytes: bytes) -> dict[str, int]:
    """Extract width/height if Pillow is installed; otherwise return empty dict."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            return {"width": width, "height": height}
    except Exception:
        return {}


def _build_default_gateway() -> LLMGateway:
    openai_client = (
        OpenAIClient(
            api_key=global_config.openai_api_key,
            chat_model_default=global_config.openai_chat_model,
            embedding_model_default=global_config.openai_embedding_model,
            vision_model_default=global_config.openai_vision_model,
        )
        if global_config.openai_api_key
        else None
    )
    gemini_client = (
        GeminiClient(
            api_key=global_config.gemini_api_key,
            chat_model_default=global_config.gemini_chat_model,
            vision_model_default=global_config.gemini_vision_model,
        )
        if global_config.gemini_api_key
        else None
    )
    local_client = LocalClient(
        chat_model_default=global_config.local_chat_model,
        embedding_model_default=global_config.local_embedding_model,
        vision_model_default=global_config.local_vision_model,
    )
    return LLMGateway(
        openai_client=openai_client,
        gemini_client=gemini_client,
        local_client=local_client,
    )


def parse_image(
    doc: RawDocument,
    llm_gateway: Optional[LLMGateway] = None,
    provider: Optional[ProviderName] = None,
    prompt_registry: Optional[PromptRegistry] = None,
) -> Optional[ParsedDocument]:
    """
    Parse an image RawDocument using a Vision-capable LLM via LLMGateway.
    """
    if not isinstance(doc.content, (bytes, bytearray)) or len(doc.content) == 0:
        logger.error(f"Image document '{doc.doc_id}' has empty or non-binary content.")
        return None

    image_bytes = bytes(doc.content)
    max_bytes = global_config.max_image_size_mb * 1024 * 1024
    if len(image_bytes) > max_bytes:
        logger.error(
            f"Image document '{doc.doc_id}' exceeds max_image_size_mb "
            f"({len(image_bytes)} bytes > {max_bytes} bytes)."
        )
        return None

    mime_type = _resolve_mime_type(doc)
    registry = prompt_registry or default_prompt_registry
    prompt = registry.image_extract(tenant_id=doc.tenant_id)
    gateway = llm_gateway or _build_default_gateway()

    try:
        logger.info(f"Parsing image '{doc.doc_id}' ({mime_type}, {len(image_bytes)} bytes) via Vision LLM...")
        vision_resp = gateway.analyze_image(
            VisionRequest(
                image_bytes=image_bytes,
                mime_type=mime_type,
                prompt=prompt,
                temperature=0.0,
                metadata={"doc_id": doc.doc_id, "tenant_id": doc.tenant_id},
            ),
            provider=provider,
        )

        extracted_text = (vision_resp.content or "").strip()
        if not extracted_text:
            logger.warning(f"Vision LLM returned empty content for image '{doc.doc_id}'.")
            return None

        dimensions = _extract_dimensions(image_bytes)
        enriched_metadata = {
            **doc.metadata,
            "doc_type": "image",
            "mime_type": mime_type,
            "size_bytes": len(image_bytes),
            "vision_model": vision_resp.model,
            **dimensions,
        }

        return ParsedDocument(
            doc_id=doc.doc_id,
            source=doc.source,
            uri=doc.uri,
            text=extracted_text,
            metadata=enriched_metadata,
            version=doc.version,
            tenant_id=doc.tenant_id,
            visibility=doc.visibility,
            visible_to=doc.visible_to,
        )
    except Exception as e:
        logger.error(f"Error parsing image document '{doc.doc_id}' with Vision LLM: {e}")
        return None
