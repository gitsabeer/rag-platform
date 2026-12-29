from retrieval.models import RawDocument, ParsedDocument

def parse_markdown(doc: RawDocument) -> ParsedDocument:
    if doc.metadata.get("ext") not in {".md", ".markdown"}:
        return None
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