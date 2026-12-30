"""
Structured metadata enrichment for ingested document chunks.

Extracts normalized `doc_type`, `source_type`, `title`, `section`, `author`,
`dates`, `keywords`, `word_count`, `char_count`, and ensures `parent_id` is set.
Runs deterministically with zero extra LLM latency by default; an optional
`llm_gateway` can be passed when LLM-generated section titles are desired.
"""

from collections import Counter
from pathlib import Path
import re
from typing import Any, List, Optional

from retrieval.models import Chunk

_EXT_TO_DOC_TYPE = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
    ".txt": "text",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".gif": "image",
    ".bmp": "image",
    ".tiff": "image",
    ".tif": "image",
}

_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*$", re.MULTILINE)
_AUTHOR_RE = re.compile(
    r"(?:^|\n)\s*(?:author|written\s+by|prepared\s+by|owner)\s*:\s*([^\n|]{2,80})",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:"
    r"\d{4}-\d{2}-\d{2}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r")\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_\-]{1,}\b")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "his", "how", "if", "in", "into", "is", "it", "its", "may",
    "more", "most", "must", "new", "no", "not", "of", "on", "only", "or",
    "other", "our", "out", "over", "per", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "under", "up", "upon", "us",
    "use", "used", "using", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "will", "with", "within", "without", "would",
    "you", "your", "based", "all", "any", "each", "also", "about", "after",
    "before", "between", "both", "during", "including", "provide", "provides",
}


def _infer_doc_type(md: dict[str, Any], doc_id: str) -> str:
    ext = (md.get("ext") or "").lower().strip()
    if not ext:
        candidate = md.get("filename") or md.get("uri") or doc_id or ""
        ext = Path(str(candidate)).suffix.lower()
    if ext in _EXT_TO_DOC_TYPE:
        return _EXT_TO_DOC_TYPE[ext]
    mime = (md.get("mime_type") or "").lower()
    if mime.startswith("image/"):
        return "image"
    if "pdf" in mime:
        return "pdf"
    if "html" in mime:
        return "html"
    if "word" in mime or "docx" in mime:
        return "docx"
    return "text"


def _infer_source_type(md: dict[str, Any], doc_type: str) -> str:
    uri = str(md.get("uri") or "").lower()
    source = str(md.get("source") or "").lower()
    if uri.startswith("s3://") or source == "s3":
        return "s3"
    if uri.startswith("upload://") or source == "upload":
        return "upload"
    if "confluence" in source or "atlassian.net/wiki" in uri:
        return "confluence"
    if "notion" in source or "notion.so" in uri:
        return "notion"
    if uri.startswith("http://") or uri.startswith("https://"):
        return "web"
    return doc_type


def _extract_title_and_section(text: str, md: dict[str, Any], doc_id: str) -> tuple[str, str]:
    headings = [m.group(1).strip() for m in _HEADING_RE.finditer(text)]
    existing_title = (md.get("title") or "").strip()
    existing_section = (md.get("section") or "").strip()

    if not existing_title:
        if headings:
            existing_title = headings[0]
        else:
            filename = md.get("filename") or Path(doc_id).name
            existing_title = re.sub(r"[_\-]+", " ", Path(str(filename)).stem).strip() or doc_id

    if not existing_section:
        existing_section = headings[-1] if headings else existing_title

    return existing_title, existing_section


def _extract_author(text: str, md: dict[str, Any]) -> Optional[str]:
    existing = (md.get("author") or "").strip()
    if existing:
        return existing
    match = _AUTHOR_RE.search(text)
    if match:
        return match.group(1).strip().rstrip(".,;")
    return None


def _extract_dates(text: str, md: dict[str, Any]) -> List[str]:
    existing = md.get("dates")
    if isinstance(existing, list) and existing:
        return [str(d) for d in existing]
    seen: list[str] = []
    for match in _DATE_RE.finditer(text):
        val = match.group(0).strip()
        if val not in seen:
            seen.append(val)
    return seen


def _extract_keywords(text: str, max_keywords: int = 8) -> List[str]:
    """
    Fast deterministic keyword extractor preserving uppercase acronyms (SLA, PTO, TTL)
    and ranking salient content terms by frequency.
    """
    counts: Counter[str] = Counter()
    display_form: dict[str, str] = {}

    for match in _TOKEN_RE.finditer(text):
        raw = match.group(0)
        low = raw.lower()
        if low in _STOPWORDS or len(low) < 2:
            continue
        # Skip pure 2-letter lowercase words unless uppercase acronym (e.g., HR, AI, S3)
        if len(raw) == 2 and not raw.isupper():
            continue
        counts[low] += 1
        # Prefer uppercase acronym form when encountered
        if low not in display_form or (raw.isupper() and not display_form[low].isupper()):
            display_form[low] = raw if raw.isupper() else low

    ranked = sorted(
        counts.items(),
        key=lambda kv: (kv[1], display_form[kv[0]].isupper(), len(kv[0])),
        reverse=True,
    )
    return [display_form[k] for k, _ in ranked[:max_keywords]]


def enrich_metadata(
    chunk: Chunk,
    extra: dict | None = None,
    max_keywords: int = 8,
) -> Chunk:
    """
    Enriches chunk metadata with structured document and section attributes:
      - doc_type, source_type
      - title, section, parent_id
      - author (when present), dates, keywords
      - word_count, char_count
    """
    md = dict(chunk.metadata)
    if extra:
        md.update(extra)

    doc_type = md.get("doc_type") or _infer_doc_type(md, chunk.doc_id)
    md["doc_type"] = doc_type
    md.setdefault("source_type", _infer_source_type(md, doc_type))
    md.setdefault("parent_id", chunk.doc_id)

    title, section = _extract_title_and_section(chunk.text, md, chunk.doc_id)
    md["title"] = title
    md["section"] = section

    author = _extract_author(chunk.text, md)
    if author:
        md["author"] = author

    dates = _extract_dates(chunk.text, md)
    if dates:
        md["dates"] = dates

    if not md.get("keywords"):
        md["keywords"] = _extract_keywords(chunk.text, max_keywords=max_keywords)

    md["word_count"] = len(chunk.text.split())
    md["char_count"] = len(chunk.text)

    chunk.metadata = md
    return chunk
