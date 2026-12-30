"""
Read-only SQL connector for document ingestion (supports SQLite and PostgreSQL/DB-API 2.0).
Executes a validated SELECT query and converts rows into Markdown RawDocuments.
"""

import hashlib
import re
import sqlite3
from typing import Any, Iterable, List, Optional, Sequence

from retrieval.models import RawDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)


def _validate_readonly_query(query: str) -> str:
    cleaned = (query or "").strip().rstrip(";")
    if not cleaned:
        raise ValueError("SQL query must not be empty.")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        raise ValueError("SQLConnector only permits read-only SELECT / WITH queries.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if _FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("SQLConnector rejected query containing mutating SQL keywords.")
    return cleaned


class SQLConnector:
    """
    Streams rows from a SQLite or PostgreSQL database query as Markdown RawDocuments.
    """

    def __init__(
        self,
        connection_uri: str,
        query: str,
        id_column: Optional[str] = None,
        title_column: Optional[str] = None,
        text_columns: Optional[Sequence[str]] = None,
        subject: str = "database",
        tenant_id: str = "default",
        visibility: str = "tenant",
        visible_to: Optional[List[str]] = None,
        connection: Optional[Any] = None,
    ):
        self.connection_uri = connection_uri
        self.query = _validate_readonly_query(query)
        self.id_column = id_column
        self.title_column = title_column
        self.text_columns = list(text_columns) if text_columns else None
        self.subject = subject
        self.tenant_id = tenant_id
        self.visibility = visibility
        self.visible_to = list(visible_to or [])
        self._injected_conn = connection

    def _open_connection(self) -> tuple[Any, bool]:
        if self._injected_conn is not None:
            return self._injected_conn, False

        uri = (self.connection_uri or "").strip()
        if uri.startswith("sqlite:///"):
            db_path = uri[len("sqlite:///") :]
            return sqlite3.connect(db_path), True
        if uri.startswith("sqlite://"):
            db_path = uri[len("sqlite://") :]
            return sqlite3.connect(db_path), True
        if uri.startswith("postgresql://") or uri.startswith("postgres://"):
            import psycopg

            return psycopg.connect(uri), True
        # Plain file path fallback for SQLite
        return sqlite3.connect(uri), True

    def load_documents(self) -> Iterable[RawDocument]:
        conn, should_close = self._open_connection()
        try:
            cur = conn.cursor()
            cur.execute(self.query)
            col_names = [desc[0] for desc in (cur.description or [])]
            rows = cur.fetchall()
        finally:
            if should_close:
                conn.close()

        for idx, row in enumerate(rows):
            record = dict(zip(col_names, row)) if not isinstance(row, dict) else dict(row)
            row_id = str(
                record.get(self.id_column)
                if (self.id_column and self.id_column in record)
                else idx + 1
            )
            title = str(
                record.get(self.title_column)
                if (self.title_column and self.title_column in record)
                else f"Record {row_id}"
            )
            cols = self.text_columns or list(record.keys())
            lines = [f"# {title}", ""]
            for col in cols:
                if col in record and record[col] is not None:
                    lines.append(f"**{col}:** {record[col]}")
            markdown = "\n".join(lines).strip() + "\n"
            raw_bytes = markdown.encode("utf-8")

            doc_id = f"{self.subject}/sql_{row_id}"
            yield RawDocument(
                doc_id=doc_id,
                source="sql",
                uri=f"sql://{self.subject}/{row_id}",
                content=raw_bytes,
                metadata={
                    "ext": ".md",
                    "filename": f"sql_{row_id}.md",
                    "title": title,
                    "subject": self.subject,
                    "mime_type": "text/markdown",
                    "row_id": row_id,
                },
                version=hashlib.sha256(raw_bytes).hexdigest()[:12],
                tenant_id=self.tenant_id,
                visibility=self.visibility,
                visible_to=self.visible_to,
            )
