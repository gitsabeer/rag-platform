"""
Tests for:
- GeminiClient migrated to official `google-genai` SDK (chat, batch embed, vision, rerank)
- S3Connector, ConfluenceConnector, and NotionConnector
- table_handler (Markdown/HTML table extraction, header-repeating splits, semantic_chunk integration)
"""

import io
from unittest.mock import MagicMock

from config.settings import global_config
from ingestion.chunking.semantic_chunker import semantic_chunk
from ingestion.chunking.table_handler import (
    extract_markdown_tables,
    html_tables_to_markdown,
    split_large_table,
)
from ingestion.connectors.confluence import ConfluenceConnector
from ingestion.connectors.notion import NotionConnector
from ingestion.connectors.s3 import S3Connector
from ingestion.parsers.html_parser import parse_html
from llm_gateway.gemini_client import GeminiClient
from retrieval.models import (
    ChatMessage,
    ChatRequest,
    EmbeddingRequest,
    ParsedDocument,
    RerankRequest,
    RetrievedChunk,
    VisionRequest,
)


def test_gemini_client_google_genai_chat_embed_vision_rerank():
    fake_sdk = MagicMock()
    fake_sdk.models.generate_content.return_value = MagicMock(text="Gemini 2 response")
    fake_sdk.models.embed_content.return_value = MagicMock(
        embeddings=[MagicMock(values=[0.1, 0.2, 0.3]), MagicMock(values=[0.4, 0.5, 0.6])]
    )

    client = GeminiClient(api_key="test-key", client=fake_sdk)

    # Chat with system_instruction
    chat_res = client.chat(
        ChatRequest(
            messages=[
                ChatMessage(role="system", content="Be concise."),
                ChatMessage(role="user", content="Hello"),
            ]
        )
    )
    assert chat_res.content == "Gemini 2 response"
    call_kwargs = fake_sdk.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == global_config.gemini_chat_model
    assert call_kwargs["config"].system_instruction == "Be concise."

    # Batch embeddings in a single call
    emb_res = client.embed(EmbeddingRequest(texts=["a", "b"]))
    assert emb_res.embeddings == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert fake_sdk.models.embed_content.call_args.kwargs["model"] == global_config.gemini_embedding_model

    # Vision analysis via Part.from_bytes
    vis_res = client.analyze_image(
        VisionRequest(image_bytes=b"\x89PNG\r\n\x1a\nfake", mime_type="image/png", prompt="Describe")
    )
    assert vis_res.content == "Gemini 2 response"
    assert fake_sdk.models.generate_content.call_args.kwargs["model"] == global_config.gemini_vision_model
    vis_contents = fake_sdk.models.generate_content.call_args.kwargs["contents"]
    assert vis_contents[0] == "Describe"
    assert vis_contents[1].inline_data.mime_type == "image/png"

    # Rerank
    fake_sdk.models.generate_content.return_value = MagicMock(text="2.5\n9.8")
    chunks = [
        RetrievedChunk(chunk_id="c1", doc_id="d1", text="low", metadata={}, score=0.5, source="v"),
        RetrievedChunk(chunk_id="c2", doc_id="d2", text="high", metadata={}, score=0.4, source="v"),
    ]
    rr = client.rerank(RerankRequest(query="best", chunks=chunks, top_k=2))
    assert rr.chunks[0].chunk_id == "c2" and rr.chunks[0].score == 9.8


def test_s3_connector_streams_supported_documents():
    fake_s3 = MagicMock()
    fake_paginator = MagicMock()
    fake_paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "docs/guide.md", "ETag": '"abc123"', "LastModified": "2026-01-01T00:00:00Z"},
                {"Key": "docs/ignore.exe", "ETag": '"zzz"'},
                {"Key": "docs/", "ETag": '"dir"'},
            ]
        }
    ]
    fake_s3.get_paginator.return_value = fake_paginator
    fake_s3.get_object.return_value = {
        "Body": io.BytesIO(b"# S3 Guide\n\nContent from bucket."),
        "ContentType": "text/markdown",
    }

    connector = S3Connector(bucket="my-kb", prefix="docs/", tenant_id="acme", s3_client=fake_s3)
    docs = list(connector.load_documents())

    assert len(docs) == 1
    assert docs[0].doc_id == "docs/guide.md"
    assert docs[0].uri == "s3://my-kb/docs/guide.md"
    assert docs[0].version == "abc123"
    assert docs[0].tenant_id == "acme"
    assert docs[0].metadata["ext"] == ".md"


def test_confluence_connector_paginates_and_parses_html():
    fake_session = MagicMock()
    fake_session.headers = {}
    resp = MagicMock()
    resp.json.return_value = {
        "results": [
            {
                "id": "12345",
                "title": "Runbook",
                "space": {"key": "ENG"},
                "version": {"number": 4},
                "body": {"storage": {"value": "<p>Restart service safely.</p>"}},
                "_links": {"webui": "/spaces/ENG/pages/12345"},
            }
        ],
        "_links": {},
    }
    fake_session.get.return_value = resp

    conn = ConfluenceConnector(
        base_url="https://acme.atlassian.net/wiki",
        email="bot@acme.com",
        api_token="tok",
        tenant_id="acme",
        session=fake_session,
    )
    docs = list(conn.fetch_space_pages("ENG"))
    assert len(docs) == 1
    assert docs[0].doc_id == "confluence:12345"
    assert docs[0].version == "v4"
    assert docs[0].metadata["space_key"] == "ENG"

    parsed = parse_html(docs[0])
    assert parsed is not None
    assert "Runbook" in parsed.text
    assert "Restart service safely." in parsed.text


def test_notion_connector_renders_blocks_and_tables_to_markdown():
    fake_session = MagicMock()
    fake_session.headers = {}

    query_resp = MagicMock()
    query_resp.json.return_value = {
        "results": [
            {
                "id": "page-1",
                "url": "https://www.notion.so/page1",
                "last_edited_time": "2026-06-01T12:00:00Z",
                "properties": {
                    "Name": {"type": "title", "title": [{"plain_text": "SLA Matrix"}]}
                },
            }
        ],
        "has_more": False,
    }
    fake_session.post.return_value = query_resp

    def fake_get(url, params=None, timeout=30.0):
        r = MagicMock()
        if "/blocks/page-1/children" in url:
            r.json.return_value = {
                "results": [
                    {"id": "b1", "type": "heading_2", "heading_2": {"rich_text": [{"plain_text": "Tiers"}]}, "has_children": False},
                    {"id": "t1", "type": "table", "table": {}, "has_children": True},
                ],
                "has_more": False,
            }
        elif "/blocks/t1/children" in url:
            r.json.return_value = {
                "results": [
                    {"type": "table_row", "table_row": {"cells": [[{"plain_text": "Plan"}], [{"plain_text": "Uptime"}]]}},
                    {"type": "table_row", "table_row": {"cells": [[{"plain_text": "Pro"}], [{"plain_text": "99.9%"}]]}},
                ],
                "has_more": False,
            }
        return r

    fake_session.get.side_effect = fake_get

    conn = NotionConnector(api_token="secret_notion", tenant_id="acme", session=fake_session)
    docs = list(conn.fetch_database("db-1"))
    assert len(docs) == 1
    md = docs[0].content.decode("utf-8")
    assert "# SLA Matrix" in md
    assert "## Tiers" in md
    assert "| Plan | Uptime |" in md
    assert "| Pro | 99.9% |" in md


def test_table_handler_and_semantic_chunk_preserves_tables_with_headers():
    md_doc = (
        "Intro paragraph before table.\n\n"
        "| Plan | Price | SLA |\n"
        "| --- | --- | --- |\n"
        "| Starter | $10 | 99.0% |\n"
        "| Growth | $50 | 99.5% |\n"
        "| Enterprise | $200 | 99.99% |\n\n"
        "Closing paragraph after table."
    )

    tables = extract_markdown_tables(md_doc)
    assert len(tables) == 1
    assert tables[0].headers == ["Plan", "Price", "SLA"]
    assert len(tables[0].rows) == 3

    # Force split of large table -> header row must repeat in every chunk
    split_parts = split_large_table(tables[0].markdown, max_chars=75)
    assert len(split_parts) >= 2
    assert all(part.startswith("| Plan | Price | SLA |\n| --- | --- | --- |") for part in split_parts)

    # HTML table conversion
    html_tables = html_tables_to_markdown(
        "<table><tr><th>Key</th><th>Val</th></tr><tr><td>A</td><td>1</td></tr></table>"
    )
    assert html_tables == ["| Key | Val |\n| --- | --- |\n| A | 1 |"]

    # semantic_chunk keeps table chunks distinct and marks has_table=True
    parsed = ParsedDocument(
        doc_id="pricing.md",
        source="filesystem",
        uri="/pricing.md",
        text=md_doc,
        metadata={"ext": ".md"},
        tenant_id="acme",
    )
    chunks = list(semantic_chunk(parsed, max_chars=500))
    table_chunks = [c for c in chunks if c.metadata.get("has_table")]
    prose_chunks = [c for c in chunks if not c.metadata.get("has_table")]
    assert len(table_chunks) == 1
    assert "| Enterprise | $200 | 99.99% |" in table_chunks[0].text
    assert len(prose_chunks) == 2
