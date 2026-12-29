import html
from html.parser import HTMLParser
import re
from typing import Optional

from retrieval.models import ParsedDocument, RawDocument

_SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "header", "footer", "main", "aside",
    "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "hr", "blockquote", "pre",
}


class _CleanTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []
        self.title: str = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs):
        tag_l = tag.lower()
        if tag_l in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag_l == "title":
            self._in_title = True
        elif tag_l in _BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n\n")

    def handle_endtag(self, tag: str):
        tag_l = tag.lower()
        if tag_l in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_l == "title":
            self._in_title = False
        elif tag_l in _BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n\n")

    def handle_data(self, data: str):
        if self._skip_depth > 0:
            return
        text = html.unescape(data)
        if self._in_title and not self.title:
            self.title = text.strip()
        self._parts.append(text)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        joined = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()


def parse_html(doc: RawDocument) -> Optional[ParsedDocument]:
    if doc.metadata.get("ext", "").lower() not in {".html", ".htm"}:
        return None
    raw_html = (
        doc.content.decode("utf-8", errors="ignore")
        if isinstance(doc.content, (bytes, bytearray))
        else str(doc.content)
    )

    extractor = _CleanTextExtractor()
    extractor.feed(raw_html)
    extractor.close()
    clean_text = extractor.get_text()

    metadata = {**doc.metadata, "doc_type": "html"}
    if extractor.title:
        metadata.setdefault("title", extractor.title)

    return ParsedDocument(
        doc_id=doc.doc_id,
        source=doc.source,
        uri=doc.uri,
        text=clean_text,
        metadata=metadata,
        version=doc.version,
        tenant_id=doc.tenant_id,
        visibility=doc.visibility,
        visible_to=doc.visible_to,
    )
