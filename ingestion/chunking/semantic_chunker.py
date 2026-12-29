import uuid
import re
from typing import Iterable, List
from ingestion.chunking.table_handler import segment_text_and_tables, split_large_table
from retrieval.models import ParsedDocument, Chunk


_PAGE_MARKER_RE = re.compile(r"^\[Page\s+(\d+)\]\s*\n?", re.IGNORECASE)


def _split_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in text.split("\n\n")]
    return [p for p in parts if p]


def semantic_chunk(
    doc: ParsedDocument,
    max_chars: int = 1200,
    overlap_chars: int = 200,
) -> Iterable[Chunk]:
    """
    Splits ParsedDocument text into semantic chunks while:
      - propagating [Page N] markers into chunk metadata
      - keeping Markdown tables intact (repeating headers when oversized tables split)
      - generating deterministic RFC 4122 UUIDv5 IDs for idempotent re-ingestion
    """
    buf = ""
    order = 0
    current_page = int(doc.metadata.get("page", 1))
    buf_page = current_page

    for segment, is_table in segment_text_and_tables(doc.text):
        if is_table:
            if buf:
                yield _make_chunk(doc, buf, order, page=buf_page, has_table=False)
                order += 1
                buf = ""
            for table_part in split_large_table(segment, max_chars=max_chars):
                yield _make_chunk(doc, table_part, order, page=current_page, has_table=True)
                order += 1
            continue

        for p in _split_paragraphs(segment):
            match = _PAGE_MARKER_RE.match(p)
            if match:
                current_page = int(match.group(1))
                p = _PAGE_MARKER_RE.sub("", p).strip()
                if not p:
                    continue

            if not buf:
                buf_page = current_page

            if len(buf) + len(p) + 2 <= max_chars:
                buf = f"{buf}\n\n{p}" if buf else p
            else:
                if buf:
                    yield _make_chunk(doc, buf, order, page=buf_page, has_table=False)
                    order += 1
                buf = p
                buf_page = current_page

    if buf:
        yield _make_chunk(doc, buf, order, page=buf_page, has_table=False)


def _deterministic_chunk_id(tenant_id: str, doc_id: str, version: str, order: int) -> str:
    """Generate a deterministic RFC 4122 UUID so re-ingestion upserts instead of duplicating."""
    key = f"{tenant_id}:{doc_id}:{version}:{order}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _make_chunk(
    doc: ParsedDocument,
    text: str,
    order: int,
    page: int = 1,
    has_table: bool = False,
) -> Chunk:
    return Chunk(
        chunk_id=_deterministic_chunk_id(doc.tenant_id, doc.doc_id, doc.version, order),
        doc_id=doc.doc_id,
        text=text.strip(),
        metadata={
            **doc.metadata,
            "source": doc.metadata.get("filename") or doc.source,
            "uri": doc.uri,
            "page": page,
            "order": order,
            "has_table": has_table,
        },
        order=order,
        version=doc.version,
        tenant_id=doc.tenant_id,
        visibility=doc.visibility,
        visible_to=doc.visible_to,
    )

class SemanticChunker:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def chunk(self, doc: ParsedDocument, max_tokens: int = 512) -> List[Chunk]:
        text = doc.text

        # Split by sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)

        chunks = []
        current_chunk = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence.split())
            if current_len + sentence_len <= max_tokens:
                current_chunk.append(sentence)
                current_len += sentence_len
            else:
                if current_chunk:
                    chunks.append(
                        self._create_chunk(
                            " ".join(current_chunk),
                            doc,
                            len(chunks)
                        )
                    )
                current_chunk = [sentence]
                current_len = sentence_len

        if current_chunk:
            chunks.append(
                self._create_chunk(
                    " ".join(current_chunk),
                    doc,
                    len(chunks)
                )
            )

        return chunks

    def _create_chunk(self, text: str, doc: ParsedDocument, index: int) -> Chunk:
        return Chunk(
            chunk_id=_deterministic_chunk_id(doc.tenant_id, doc.doc_id, doc.version, index),
            doc_id=doc.doc_id,
            text=text,
            metadata=doc.metadata,
            order=index,
            version=doc.version,
            tenant_id=doc.tenant_id,
            visibility=doc.visibility,
            visible_to=doc.visible_to,
        )