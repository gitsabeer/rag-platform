from typing import Optional
from llm_gateway.router import LLMGateway
from retrieval.models import RawDocument, ParsedDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)
from .pdf_parser import parse_pdf
from .markdown_parser import parse_markdown
from .html_parser import parse_html
from .text_parser import parse_text
from .docx_parser import parse_docx
from .image_parser import IMAGE_EXTENSIONS, parse_image


def parse_document(
    doc: RawDocument,
    llm_gateway: Optional[LLMGateway] = None,
) -> Optional[ParsedDocument]:
    ext = doc.metadata.get("ext", "").lower()

    if ext == ".pdf":
        return parse_pdf(doc, llm_gateway=llm_gateway)
    elif ext in {".md", ".markdown"}:
        return parse_markdown(doc)
    elif ext in {".html", ".htm"}:
        return parse_html(doc)
    elif ext == ".txt":
        return parse_text(doc)
    elif ext == ".docx":
        return parse_docx(doc)
    elif ext in IMAGE_EXTENSIONS:
        return parse_image(doc, llm_gateway=llm_gateway)
    elif ext == ".doc":
        logger.warning(f"Warning: .doc (legacy) parsing is not fully supported. Attempting to read as plain text: {doc.uri}")
        return parse_text(doc)
    # fallback: treat as plain text
    try:
        text = doc.content.decode("utf-8", errors="ignore")
    except Exception as e:
        logger.error(f"Error parsing document {doc.doc_id}: {e}")
        return None
    return ParsedDocument(
        doc_id=doc.doc_id,
        source=doc.source,
        uri=doc.uri,
        text=text,
        metadata=doc.metadata,
        version=doc.version,
        tenant_id=doc.tenant_id,
        visibility=doc.visibility,
        visible_to=doc.visible_to,
    )

