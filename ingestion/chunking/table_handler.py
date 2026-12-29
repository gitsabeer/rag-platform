"""
Structured table extraction and table-preserving splitting for RAG chunking.

Ensures Markdown and HTML tables are preserved intact (not sliced mid-row) and
repeats table headers automatically when an oversized table must be split across chunks.
"""

import html
from html.parser import HTMLParser
import re
from typing import List, Tuple

from pydantic import BaseModel

_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


class TableBlock(BaseModel):
    markdown: str
    headers: List[str]
    rows: List[List[str]]
    start_line: int
    end_line: int


def _split_pipe_row(line: str) -> List[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return bool(s) and "|" in s


def segment_text_and_tables(text: str) -> List[Tuple[str, bool]]:
    """
    Splits Markdown/plain text into an ordered list of `(segment_text, is_table)` tuples
    so downstream chunkers can keep tables intact and repeat headers on oversized splits.
    """
    lines = text.splitlines()
    segments: List[Tuple[str, bool]] = []
    prose_buf: List[str] = []

    i = 0
    n = len(lines)
    while i < n:
        if i + 1 < n and _is_table_row(lines[i]) and _TABLE_SEP_RE.match(lines[i + 1]):
            if prose_buf:
                prose_text = "\n".join(prose_buf).strip()
                if prose_text:
                    segments.append((prose_text, False))
                prose_buf = []

            table_lines = [lines[i], lines[i + 1]]
            j = i + 2
            while j < n and _is_table_row(lines[j]):
                table_lines.append(lines[j])
                j += 1

            segments.append(("\n".join(table_lines).strip(), True))
            i = j
        else:
            prose_buf.append(lines[i])
            i += 1

    if prose_buf:
        prose_text = "\n".join(prose_buf).strip()
        if prose_text:
            segments.append((prose_text, False))

    return segments


def extract_markdown_tables(text: str) -> List[TableBlock]:
    """Extracts all Markdown pipe tables with parsed headers, rows, and line offsets."""
    lines = text.splitlines()
    tables: List[TableBlock] = []
    i = 0
    n = len(lines)

    while i < n:
        if i + 1 < n and _is_table_row(lines[i]) and _TABLE_SEP_RE.match(lines[i + 1]):
            start = i
            headers = _split_pipe_row(lines[i])
            rows: List[List[str]] = []
            j = i + 2
            while j < n and _is_table_row(lines[j]):
                rows.append(_split_pipe_row(lines[j]))
                j += 1
            tables.append(
                TableBlock(
                    markdown="\n".join(lines[start:j]).strip(),
                    headers=headers,
                    rows=rows,
                    start_line=start,
                    end_line=j - 1,
                )
            )
            i = j
        else:
            i += 1

    return tables


def split_large_table(table_md: str, max_chars: int = 1200) -> List[str]:
    """
    Keeps a Markdown table atomic when <= max_chars.
    If larger, splits by data rows while repeating the header + separator row on every chunk.
    """
    cleaned = table_md.strip()
    if len(cleaned) <= max_chars:
        return [cleaned]

    lines = cleaned.splitlines()
    if len(lines) <= 2:
        return [cleaned]

    header_block = f"{lines[0]}\n{lines[1]}"
    chunks: List[str] = []
    current_rows: List[str] = []
    current_len = len(header_block)

    for row in lines[2:]:
        if current_rows and current_len + len(row) + 1 > max_chars:
            chunks.append(header_block + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_block) + len(row) + 1
        else:
            current_rows.append(row)
            current_len += len(row) + 1

    if current_rows:
        chunks.append(header_block + "\n" + "\n".join(current_rows))

    return chunks


class _HTMLTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self._in_table = False
        self._in_cell = False
        self._current_table: List[List[str]] = []
        self._current_row: List[str] = []
        self._cell_buf: List[str] = []

    def handle_starttag(self, tag: str, attrs):
        t = tag.lower()
        if t == "table":
            self._in_table = True
            self._current_table = []
        elif t == "tr" and self._in_table:
            self._current_row = []
        elif t in {"td", "th"} and self._in_table:
            self._in_cell = True
            self._cell_buf = []

    def handle_endtag(self, tag: str):
        t = tag.lower()
        if t in {"td", "th"} and self._in_cell:
            cell_text = re.sub(r"\s+", " ", html.unescape("".join(self._cell_buf))).strip()
            self._current_row.append(cell_text.replace("|", "\\|"))
            self._in_cell = False
        elif t == "tr" and self._in_table:
            if self._current_row:
                self._current_table.append(self._current_row)
            self._current_row = []
        elif t == "table" and self._in_table:
            if self._current_table:
                self.tables.append(self._current_table)
            self._in_table = False

    def handle_data(self, data: str):
        if self._in_cell:
            self._cell_buf.append(data)


def html_tables_to_markdown(raw_html: str) -> List[str]:
    """Converts HTML <table> elements into Markdown pipe tables."""
    parser = _HTMLTableParser()
    parser.feed(raw_html)
    parser.close()

    md_tables: List[str] = []
    for rows in parser.tables:
        col_count = max(len(r) for r in rows)
        normalized = [r + [""] * (col_count - len(r)) for r in rows]
        header = "| " + " | ".join(normalized[0]) + " |"
        sep = "| " + " | ".join(["---"] * col_count) + " |"
        body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
        md_tables.append("\n".join([header, sep, *body]))

    return md_tables
