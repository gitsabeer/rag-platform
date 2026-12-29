from typing import Optional
import io
from retrieval.models import RawDocument, ParsedDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)

try:
    import docx
except ImportError:
    docx = None

def parse_docx(doc: RawDocument) -> Optional[ParsedDocument]:
    """
    Parses Word documents (.docx) using python-docx.
    """
    if docx is None:
        logger.error("Error: python-docx not installed. Cannot parse .docx files.")
        return None

    try:
        f = io.BytesIO(doc.content)
        document = docx.Document(f)
        full_text = []
        for para in document.paragraphs:
            full_text.append(para.text)
        
        return ParsedDocument(
            doc_id=doc.doc_id,
            source=doc.source,
            uri=doc.uri,
            text="\n".join(full_text),
            metadata=doc.metadata,
            version=doc.version,
            tenant_id=doc.tenant_id,
            visibility=doc.visibility,
            visible_to=doc.visible_to,
        )
    except Exception as e:
        logger.error(f"Error parsing docx document {doc.doc_id}: {e}")
        return None
