from pathlib import Path
import uuid
import re
from typing import Iterable, List, Optional
from ingestion.chunking.table_handler import segment_text_and_tables, split_large_table
from retrieval.models import ParsedDocument, Chunk


_PAGE_MARKER_RE = re.compile(r"^\[Page\s+(\d+)\]\s*\n?", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def _extract_heading(text: str) -> tuple[Optional[int], Optional[str]]:
    """Returns (heading_level, heading_title) if the first non-empty line is a Markdown heading."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _MD_HEADING_RE.match(stripped)
        if match:
            return len(match.group(1)), match.group(2).strip()
        break
    return None, None


def _derive_doc_title(doc: ParsedDocument) -> str:
    explicit = (doc.metadata.get("title") or "").strip()
    if explicit:
        return explicit

    for line in doc.text.splitlines()[:15]:
        stripped = _PAGE_MARKER_RE.sub("", line).strip()
        if not stripped:
            continue
        match = _MD_HEADING_RE.match(stripped)
        if match:
            return match.group(2).strip()
        if len(stripped) <= 100 and not stripped.startswith("|") and not stripped.endswith("."):
            return stripped
        break

    filename = doc.metadata.get("filename") or Path(doc.doc_id).name
    stem = Path(filename).stem
    return re.sub(r"[_\-]+", " ", stem).strip() or doc.doc_id


def _deterministic_parent_id(tenant_id: str, doc_id: str, version: str) -> str:
    """Stable document-level UUIDv5 shared across all chunks of a document version."""
    key = f"parent:{tenant_id}:{doc_id}:{version}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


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
      - propagating [Page N] markers, parent_id, doc_title, and active section headings
      - keeping Markdown tables intact (repeating headers when oversized tables split)
      - generating deterministic RFC 4122 UUIDv5 IDs for idempotent re-ingestion
    """
    buf = ""
    order = 0
    current_page = int(doc.metadata.get("page", 1))
    buf_page = current_page
    doc_title = _derive_doc_title(doc)
    parent_id = _deterministic_parent_id(doc.tenant_id, doc.doc_id, doc.version)
    current_section = doc_title
    buf_section = current_section

    for segment, is_table in segment_text_and_tables(doc.text):
        if is_table:
            if buf:
                yield _make_chunk(
                    doc,
                    buf,
                    order,
                    page=buf_page,
                    has_table=False,
                    parent_id=parent_id,
                    doc_title=doc_title,
                    section=buf_section,
                )
                order += 1
                buf = ""
            for table_part in split_large_table(segment, max_chars=max_chars):
                yield _make_chunk(
                    doc,
                    table_part,
                    order,
                    page=current_page,
                    has_table=True,
                    parent_id=parent_id,
                    doc_title=doc_title,
                    section=current_section,
                )
                order += 1
            continue

        for p in _split_paragraphs(segment):
            match = _PAGE_MARKER_RE.match(p)
            if match:
                current_page = int(match.group(1))
                p = _PAGE_MARKER_RE.sub("", p).strip()
                if not p:
                    continue

            heading_level, heading_title = _extract_heading(p)
            if heading_title:
                # Flush accumulated text under the previous section before starting a new section
                if buf and current_section != heading_title:
                    yield _make_chunk(
                        doc,
                        buf,
                        order,
                        page=buf_page,
                        has_table=False,
                        parent_id=parent_id,
                        doc_title=doc_title,
                        section=buf_section,
                    )
                    order += 1
                    buf = ""
                if heading_level == 1 and not doc.metadata.get("title"):
                    doc_title = heading_title
                current_section = heading_title

            if not buf:
                buf_page = current_page
                buf_section = current_section

            if len(buf) + len(p) + 2 <= max_chars:
                buf = f"{buf}\n\n{p}" if buf else p
            else:
                if buf:
                    yield _make_chunk(
                        doc,
                        buf,
                        order,
                        page=buf_page,
                        has_table=False,
                        parent_id=parent_id,
                        doc_title=doc_title,
                        section=buf_section,
                    )
                    order += 1
                buf = p
                buf_page = current_page
                buf_section = current_section

    if buf:
        yield _make_chunk(
            doc,
            buf,
            order,
            page=buf_page,
            has_table=False,
            parent_id=parent_id,
            doc_title=doc_title,
            section=buf_section,
        )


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
    parent_id: Optional[str] = None,
    doc_title: Optional[str] = None,
    section: Optional[str] = None,
) -> Chunk:
    resolved_title = doc_title or _derive_doc_title(doc)
    resolved_parent = parent_id or _deterministic_parent_id(doc.tenant_id, doc.doc_id, doc.version)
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
            "parent_id": resolved_parent,
            "title": resolved_title,
            "section": section or resolved_title,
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