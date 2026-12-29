from typing import Optional
from retrieval.models import RawDocument, ParsedDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)

def parse_text(doc: RawDocument) -> Optional[ParsedDocument]:
    """
    Parses plain text documents (.txt).
    """
    try:
        text = doc.content.decode("utf-8", errors="ignore") if isinstance(doc.content, bytes) else doc.content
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
    except Exception as e:
        logger.error(f"Error parsing text document {doc.doc_id}: {e}")
        return None
