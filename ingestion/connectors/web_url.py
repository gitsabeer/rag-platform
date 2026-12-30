"""
Web URL / lightweight same-host crawler connector for document ingestion.
Fetches HTTP(S) pages and emits RawDocuments ready for `html_parser` or `text_parser`.
"""

from collections import deque
from collections.abc import MutableMapping
import hashlib
from html.parser import HTMLParser
from typing import Any, Iterable, List, Optional, Sequence, Set
from urllib.parse import urljoin, urlparse
import requests

from retrieval.models import RawDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)


class _LinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: List[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.links.append(v.strip())


def _validate_http_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Only http:// and https:// URLs are allowed (got: {url!r}).")
    return parsed.geturl()


def _url_to_doc_id(url: str, subject: str = "web") -> str:
    parsed = urlparse(url)
    path_slug = parsed.path.strip("/").replace("/", "_") or "index"
    if len(path_slug) > 60:
        path_slug = path_slug[:60]
    short_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    return f"{subject}/{parsed.netloc}_{path_slug}_{short_hash}"


class WebURLConnector:
    """
    Fetches one or more web URLs (with optional same-host link crawling up to `max_depth`)
    and yields RawDocument objects.
    """

    def __init__(
        self,
        urls: Sequence[str],
        tenant_id: str = "default",
        subject: str = "web",
        visibility: str = "tenant",
        visible_to: Optional[List[str]] = None,
        max_depth: int = 0,
        max_pages: int = 25,
        same_host_only: bool = True,
        headers: Optional[dict[str, str]] = None,
        timeout: float = 20.0,
        session: Optional[Any] = None,
    ):
        if not urls:
            raise ValueError("WebURLConnector requires at least one URL.")
        self.seed_urls = [_validate_http_url(u) for u in urls]
        self.tenant_id = tenant_id
        self.subject = subject
        self.visibility = visibility
        self.visible_to = list(visible_to or [])
        self.max_depth = max(0, int(max_depth))
        self.max_pages = max(1, int(max_pages))
        self.same_host_only = same_host_only
        self.timeout = timeout

        self.session = session if session is not None else requests.Session()
        default_headers = {
            "User-Agent": "RAGPlatform/1.0 (https://github.com/gitsabeer/rag-platform)",
        }
        if headers:
            default_headers.update(headers)
        if hasattr(self.session, "headers") and isinstance(self.session.headers, MutableMapping):
            self.session.headers.update(default_headers)

    def load_documents(self) -> Iterable[RawDocument]:
        allowed_hosts = {urlparse(u).netloc.lower() for u in self.seed_urls}
        visited: Set[str] = set()
        queue: deque[tuple[str, int]] = deque((u, 0) for u in self.seed_urls)
        fetched = 0

        while queue and fetched < self.max_pages:
            url, depth = queue.popleft()
            canonical = url.split("#", 1)[0]
            if canonical in visited:
                continue
            visited.add(canonical)

            try:
                resp = self.session.get(canonical, timeout=self.timeout)
                resp.raise_for_status()
            except Exception as exc:
                logger.warning(f"WebURLConnector failed to fetch '{canonical}': {exc}")
                continue

            fetched += 1
            content_type = (resp.headers.get("Content-Type") or "text/html").split(";")[0].strip().lower()
            raw_bytes = resp.content if isinstance(resp.content, (bytes, bytearray)) else str(resp.text).encode("utf-8")

            if "html" in content_type:
                ext = ".html"
            elif "markdown" in content_type:
                ext = ".md"
            else:
                ext = ".txt"

            doc_id = _url_to_doc_id(canonical, subject=self.subject)
            filename = f"{doc_id.rsplit('/', 1)[-1]}{ext}"

            yield RawDocument(
                doc_id=doc_id,
                source="web",
                uri=canonical,
                content=bytes(raw_bytes),
                metadata={
                    "ext": ext,
                    "filename": filename,
                    "subject": self.subject,
                    "mime_type": content_type,
                    "source_url": canonical,
                },
                version=hashlib.sha256(raw_bytes).hexdigest()[:12],
                tenant_id=self.tenant_id,
                visibility=self.visibility,
                visible_to=self.visible_to,
            )

            # Crawl child links if depth budget remains
            if ext == ".html" and depth < self.max_depth and fetched < self.max_pages:
                extractor = _LinkExtractor()
                try:
                    extractor.feed(raw_bytes.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                for href in extractor.links:
                    child_url = urljoin(canonical, href).split("#", 1)[0]
                    parsed = urlparse(child_url)
                    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                        continue
                    if self.same_host_only and parsed.netloc.lower() not in allowed_hosts:
                        continue
                    if child_url not in visited:
                        queue.append((child_url, depth + 1))
