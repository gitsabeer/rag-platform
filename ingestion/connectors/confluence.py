"""
Atlassian Confluence Cloud / Data Center connector for document ingestion.
Fetches pages via REST API and emits HTML RawDocuments ready for html_parser.
"""

import html
from typing import Any, Iterable, List, Optional
import requests

from retrieval.models import RawDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)


class ConfluenceConnector:
    def __init__(
        self,
        base_url: str,
        email: Optional[str] = None,
        api_token: Optional[str] = None,
        bearer_token: Optional[str] = None,
        tenant_id: str = "default",
        visibility: str = "tenant",
        visible_to: Optional[List[str]] = None,
        timeout: float = 30.0,
        session: Optional[Any] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.tenant_id = tenant_id
        self.visibility = visibility
        self.visible_to = list(visible_to or [])
        self.timeout = timeout

        self.session = session if session is not None else requests.Session()
        if bearer_token:
            self.session.headers.update({"Authorization": f"Bearer {bearer_token}"})
        elif email and api_token:
            self.session.auth = (email, api_token)
        self.session.headers.update({"Accept": "application/json"})

    def _page_to_raw_document(self, page: dict[str, Any]) -> RawDocument:
        page_id = str(page["id"])
        title = page.get("title", f"Confluence Page {page_id}")
        space_key = (page.get("space") or {}).get("key", "")
        version_num = (page.get("version") or {}).get("number", 1)
        body_html = ((page.get("body") or {}).get("storage") or {}).get("value", "")

        web_ui = (page.get("_links") or {}).get("webui", "")
        uri = f"{self.base_url}{web_ui}" if web_ui else f"{self.base_url}/pages/{page_id}"

        wrapped_html = (
            f"<html><head><title>{html.escape(title)}</title></head>"
            f"<body><h1>{html.escape(title)}</h1>{body_html}</body></html>"
        )

        return RawDocument(
            doc_id=f"confluence:{page_id}",
            source="confluence",
            uri=uri,
            content=wrapped_html.encode("utf-8"),
            metadata={
                "ext": ".html",
                "filename": f"{title}.html",
                "title": title,
                "page_id": page_id,
                "space_key": space_key,
                "mime_type": "text/html",
            },
            version=f"v{version_num}",
            tenant_id=self.tenant_id,
            visibility=self.visibility,
            visible_to=self.visible_to,
        )

    def fetch_space_pages(
        self,
        space_key: str,
        limit: int = 50,
    ) -> Iterable[RawDocument]:
        """Paginates through all pages in a Confluence space."""
        start = 0
        url = f"{self.base_url}/rest/api/content"

        while True:
            resp = self.session.get(
                url,
                params={
                    "spaceKey": space_key,
                    "type": "page",
                    "status": "current",
                    "expand": "body.storage,version,space",
                    "limit": limit,
                    "start": start,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])

            for page in results:
                yield self._page_to_raw_document(page)

            if len(results) < limit or not (data.get("_links") or {}).get("next"):
                break
            start += len(results)

    def fetch_by_cql(self, cql: str, limit: int = 50) -> Iterable[RawDocument]:
        """Fetches Confluence pages matching a CQL query."""
        start = 0
        url = f"{self.base_url}/rest/api/content/search"

        while True:
            resp = self.session.get(
                url,
                params={
                    "cql": cql,
                    "expand": "body.storage,version,space",
                    "limit": limit,
                    "start": start,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])

            for page in results:
                yield self._page_to_raw_document(page)

            if len(results) < limit or not (data.get("_links") or {}).get("next"):
                break
            start += len(results)
