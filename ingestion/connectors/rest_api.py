"""
Generic REST API JSON connector for document ingestion.
Supports header/Bearer/API-key auth, nested JSON items extraction (`items_path`),
and next-page / cursor pagination, rendering each item into a Markdown RawDocument.
"""

from collections.abc import MutableMapping
import hashlib
from typing import Any, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urlparse
import requests

from retrieval.models import RawDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)


def _resolve_dot_path(payload: Any, path: Optional[str]) -> Any:
    if not path:
        return payload
    current = payload
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


class RestAPIConnector:
    """
    Fetches JSON records from a REST API endpoint (supporting pagination)
    and yields Markdown RawDocuments.
    """

    def __init__(
        self,
        endpoint_url: str,
        items_path: Optional[str] = None,
        next_page_path: Optional[str] = None,
        id_field: str = "id",
        title_field: str = "title",
        text_fields: Optional[Sequence[str]] = None,
        headers: Optional[Dict[str, str]] = None,
        bearer_token: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_header: str = "X-API-Key",
        params: Optional[Dict[str, Any]] = None,
        max_pages: int = 20,
        subject: str = "api",
        tenant_id: str = "default",
        visibility: str = "tenant",
        visible_to: Optional[List[str]] = None,
        timeout: float = 20.0,
        session: Optional[Any] = None,
    ):
        parsed = urlparse((endpoint_url or "").strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"RestAPIConnector requires an http(s) URL (got: {endpoint_url!r}).")

        self.endpoint_url = endpoint_url.strip()
        self.items_path = items_path
        self.next_page_path = next_page_path
        self.id_field = id_field
        self.title_field = title_field
        self.text_fields = list(text_fields) if text_fields else None
        self.params = dict(params or {})
        self.max_pages = max(1, int(max_pages))
        self.subject = subject
        self.tenant_id = tenant_id
        self.visibility = visibility
        self.visible_to = list(visible_to or [])
        self.timeout = timeout

        self.session = session if session is not None else requests.Session()
        req_headers: Dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "RAGPlatform/1.0 (https://github.com/gitsabeer/rag-platform)",
        }
        if bearer_token:
            req_headers["Authorization"] = f"Bearer {bearer_token}"
        if api_key:
            req_headers[api_key_header] = api_key
        if headers:
            req_headers.update(headers)
        if hasattr(self.session, "headers") and isinstance(self.session.headers, MutableMapping):
            self.session.headers.update(req_headers)

    def _item_to_markdown(self, item: Dict[str, Any], item_id: str, title: str) -> str:
        fields = self.text_fields or [k for k in item.keys() if k != self.id_field]
        lines = [f"# {title}", ""]
        for key in fields:
            val = item.get(key)
            if val is None or val == "":
                continue
            if isinstance(val, list):
                rendered = ", ".join(str(x) for x in val)
            elif isinstance(val, dict):
                rendered = "; ".join(f"{k}: {v}" for k, v in val.items())
            else:
                rendered = str(val)
            lines.append(f"**{key}:** {rendered}")
        return "\n".join(lines).strip() + "\n"

    def load_documents(self) -> Iterable[RawDocument]:
        url: Optional[str] = self.endpoint_url
        params: Optional[Dict[str, Any]] = dict(self.params)
        page_num = 0
        global_idx = 0

        while url and page_num < self.max_pages:
            resp = self.session.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            page_num += 1

            raw_items = _resolve_dot_path(payload, self.items_path)
            if isinstance(raw_items, dict):
                items = [raw_items]
            elif isinstance(raw_items, list):
                items = [x for x in raw_items if isinstance(x, dict)]
            else:
                items = []

            if not items:
                top_keys = list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__
                logger.warning(
                    f"RestAPIConnector extracted 0 items from '{url}' with items_path={self.items_path!r} "
                    f"(response keys: {top_keys})."
                )

            for item in items:
                global_idx += 1
                item_id = str(item.get(self.id_field) or global_idx)
                title = str(item.get(self.title_field) or f"API Item {item_id}")
                markdown = self._item_to_markdown(item, item_id, title)
                raw_bytes = markdown.encode("utf-8")

                doc_id = f"{self.subject}/api_{item_id}"
                yield RawDocument(
                    doc_id=doc_id,
                    source="api",
                    uri=f"{self.endpoint_url}#{item_id}",
                    content=raw_bytes,
                    metadata={
                        "ext": ".md",
                        "filename": f"api_{item_id}.md",
                        "title": title,
                        "subject": self.subject,
                        "mime_type": "text/markdown",
                        "api_item_id": item_id,
                    },
                    version=hashlib.sha256(raw_bytes).hexdigest()[:12],
                    tenant_id=self.tenant_id,
                    visibility=self.visibility,
                    visible_to=self.visible_to,
                )

            next_url = _resolve_dot_path(payload, self.next_page_path) if self.next_page_path else None
            if isinstance(next_url, str) and next_url.strip():
                url = next_url.strip()
                params = None  # next link already carries query params
            else:
                break
