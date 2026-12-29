"""
Notion workspace connector for document ingestion.
Fetches databases or searched pages via the Notion REST API and renders blocks
(including tables, headings, lists, and code blocks) to Markdown RawDocuments.
"""

from typing import Any, Iterable, List, Optional
import requests

from retrieval.models import RawDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)


def _rich_text_to_str(rich_text: list[dict[str, Any]]) -> str:
    return "".join(part.get("plain_text", "") for part in (rich_text or []))


def _extract_page_title(page: dict[str, Any]) -> str:
    props = page.get("properties") or {}
    for prop in props.values():
        if isinstance(prop, dict) and prop.get("type") == "title":
            title = _rich_text_to_str(prop.get("title", [])).strip()
            if title:
                return title
    return f"Notion Page {page.get('id', 'unknown')}"


class NotionConnector:
    def __init__(
        self,
        api_token: str,
        tenant_id: str = "default",
        visibility: str = "tenant",
        visible_to: Optional[List[str]] = None,
        notion_version: str = "2022-06-28",
        base_url: str = "https://api.notion.com/v1",
        timeout: float = 30.0,
        session: Optional[Any] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.tenant_id = tenant_id
        self.visibility = visibility
        self.visible_to = list(visible_to or [])
        self.timeout = timeout

        self.session = session if session is not None else requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_token}",
                "Notion-Version": notion_version,
                "Content-Type": "application/json",
            }
        )

    def _get_block_children(self, block_id: str) -> List[dict[str, Any]]:
        blocks: List[dict[str, Any]] = []
        cursor: Optional[str] = None
        url = f"{self.base_url}/blocks/{block_id}/children"

        while True:
            params: dict[str, Any] = {"page_size": 100}
            if cursor:
                params["start_cursor"] = cursor
            resp = self.session.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            blocks.extend(data.get("results", []))
            if not data.get("has_more"):
                break
            cursor = data.get("next_cursor")
        return blocks

    def _render_table(self, table_block_id: str) -> str:
        rows = self._get_block_children(table_block_id)
        md_rows: List[str] = []
        for idx, row in enumerate(rows):
            if row.get("type") != "table_row":
                continue
            cells = (row.get("table_row") or {}).get("cells", [])
            cell_texts = [_rich_text_to_str(cell).replace("|", "\\|").strip() for cell in cells]
            md_rows.append("| " + " | ".join(cell_texts) + " |")
            if idx == 0:
                md_rows.append("| " + " | ".join(["---"] * len(cell_texts)) + " |")
        return "\n".join(md_rows)

    def _blocks_to_markdown(self, block_id: str, max_depth: int = 3, _depth: int = 0) -> str:
        lines: List[str] = []
        for block in self._get_block_children(block_id):
            btype = block.get("type", "")
            payload = block.get(btype) or {}
            text = _rich_text_to_str(payload.get("rich_text", []))

            if btype == "heading_1":
                lines.append(f"# {text}")
            elif btype == "heading_2":
                lines.append(f"## {text}")
            elif btype == "heading_3":
                lines.append(f"### {text}")
            elif btype == "paragraph" and text:
                lines.append(text)
            elif btype == "bulleted_list_item":
                lines.append(f"- {text}")
            elif btype == "numbered_list_item":
                lines.append(f"1. {text}")
            elif btype == "to_do":
                checked = "x" if payload.get("checked") else " "
                lines.append(f"- [{checked}] {text}")
            elif btype == "quote":
                lines.append(f"> {text}")
            elif btype == "callout":
                lines.append(f"> {text}")
            elif btype == "code":
                lang = payload.get("language", "")
                lines.append(f"```{lang}\n{text}\n```")
            elif btype == "table":
                table_md = self._render_table(block["id"])
                if table_md:
                    lines.append(table_md)
                continue

            if block.get("has_children") and _depth < max_depth:
                child_md = self._blocks_to_markdown(block["id"], max_depth=max_depth, _depth=_depth + 1)
                if child_md:
                    lines.append(child_md)

        return "\n\n".join(line for line in lines if line.strip())

    def _page_to_raw_document(self, page: dict[str, Any]) -> RawDocument:
        page_id = str(page["id"])
        title = _extract_page_title(page)
        url = page.get("url", f"https://www.notion.so/{page_id.replace('-', '')}")
        edited = page.get("last_edited_time", "v1")
        body_md = self._blocks_to_markdown(page_id)
        full_md = f"# {title}\n\n{body_md}".strip()

        return RawDocument(
            doc_id=f"notion:{page_id}",
            source="notion",
            uri=url,
            content=full_md.encode("utf-8"),
            metadata={
                "ext": ".md",
                "filename": f"{title}.md",
                "title": title,
                "page_id": page_id,
                "last_edited_time": edited,
                "mime_type": "text/markdown",
            },
            version=str(edited),
            tenant_id=self.tenant_id,
            visibility=self.visibility,
            visible_to=self.visible_to,
        )

    def fetch_database(self, database_id: str, page_size: int = 50) -> Iterable[RawDocument]:
        """Queries a Notion database and yields each page as a Markdown RawDocument."""
        url = f"{self.base_url}/databases/{database_id}/query"
        cursor: Optional[str] = None

        while True:
            body: dict[str, Any] = {"page_size": page_size}
            if cursor:
                body["start_cursor"] = cursor
            resp = self.session.post(url, json=body, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()

            for page in data.get("results", []):
                yield self._page_to_raw_document(page)

            if not data.get("has_more"):
                break
            cursor = data.get("next_cursor")

    def search_pages(self, query: str = "", page_size: int = 50) -> Iterable[RawDocument]:
        """Searches accessible Notion pages and yields each as a Markdown RawDocument."""
        url = f"{self.base_url}/search"
        cursor: Optional[str] = None

        while True:
            body: dict[str, Any] = {
                "filter": {"value": "page", "property": "object"},
                "page_size": page_size,
            }
            if query:
                body["query"] = query
            if cursor:
                body["start_cursor"] = cursor

            resp = self.session.post(url, json=body, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()

            for page in data.get("results", []):
                yield self._page_to_raw_document(page)

            if not data.get("has_more"):
                break
            cursor = data.get("next_cursor")
