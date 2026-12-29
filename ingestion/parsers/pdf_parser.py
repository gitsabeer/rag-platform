from io import BytesIO
from pathlib import Path
from typing import Optional

from llm_gateway.router import LLMGateway
from retrieval.models import ParsedDocument, RawDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


def _extract_scanned_page_via_vision(
    page,
    doc: RawDocument,
    page_num: int,
    llm_gateway: LLMGateway,
) -> str:
    """Fallback for image-only/scanned PDF pages using Vision LLM image_parser."""
    from ingestion.parsers.image_parser import parse_image

    extracted_parts: list[str] = []
    images = getattr(page, "images", None) or []
    for idx, img in enumerate(images):
        img_bytes = getattr(img, "data", None)
        img_name = getattr(img, "name", f"page_{page_num}_img_{idx}.png")
        ext = Path(img_name).suffix.lower() or ".png"
        if not img_bytes:
            continue
        raw_img = RawDocument(
            doc_id=f"{doc.doc_id}#p{page_num}_img{idx}",
            source=doc.source,
            uri=doc.uri,
            content=img_bytes,
            metadata={"ext": ext, "page": page_num},
            version=doc.version,
            tenant_id=doc.tenant_id,
            visibility=doc.visibility,
            visible_to=doc.visible_to,
        )
        parsed_img = parse_image(raw_img, llm_gateway=llm_gateway)
        if parsed_img and parsed_img.text:
            extracted_parts.append(parsed_img.text)
    return "\n\n".join(extracted_parts)


def parse_pdf(
    doc: RawDocument,
    llm_gateway: Optional[LLMGateway] = None,
) -> ParsedDocument:
    if PdfReader is None:
        logger.error("Error: pypdf not installed. Cannot parse .pdf files.")
        return ParsedDocument(
            doc_id=doc.doc_id,
            source=doc.source,
            uri=doc.uri,
            text=doc.content.decode("utf-8", errors="ignore") if isinstance(doc.content, bytes) else doc.content,
            metadata={**doc.metadata, "doc_type": "pdf"},
            version=doc.version,
            tenant_id=doc.tenant_id,
            visibility=doc.visibility,
            visible_to=doc.visible_to,
        )

    try:
        reader = PdfReader(BytesIO(doc.content))
        page_sections: list[str] = []
        vision_pages = 0

        for page_num, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text and llm_gateway is not None:
                page_text = _extract_scanned_page_via_vision(
                    page, doc, page_num, llm_gateway
                )
                if page_text:
                    vision_pages += 1
            if page_text:
                page_sections.append(f"[Page {page_num}]\n{page_text}")

        metadata = {
            **doc.metadata,
            "doc_type": "pdf",
            "page_count": len(reader.pages),
            "vision_fallback_pages": vision_pages,
        }

        return ParsedDocument(
            doc_id=doc.doc_id,
            source=doc.source,
            uri=doc.uri,
            text="\n\n".join(page_sections),
            metadata=metadata,
            version=doc.version,
            tenant_id=doc.tenant_id,
            visibility=doc.visibility,
            visible_to=doc.visible_to,
        )
    except Exception as e:
        logger.error(f"Error parsing PDF document {doc.doc_id}: {e}")
        return ParsedDocument(
            doc_id=doc.doc_id,
            source=doc.source,
            uri=doc.uri,
            text=f"[Error parsing PDF: {e}]",
            metadata={**doc.metadata, "doc_type": "pdf"},
            version=doc.version,
            tenant_id=doc.tenant_id,
            visibility=doc.visibility,
            visible_to=doc.visible_to,
        )
