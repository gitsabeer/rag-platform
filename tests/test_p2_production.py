"""
Tests covering P2 production deliverables:
- Clean HTML parsing (script/style stripping & title extraction)
- PDF per-page markers, scanned-page Vision LLM fallback, and chunk page propagation
- Durable SQLiteMetricsStore, JSONL dataset_builder, and offline ragas_runner evaluator
- Incremental watch_changes diffing and event processing
- Real summarize workflow & stage latency / model telemetry capture via FastAPI
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.api.routes_feedback import get_metrics_store
from app.api.routes_rag import get_rag_graph
from app.main import app
from evaluation.dataset_builder import build_eval_dataset
from evaluation.metrics_store import SQLiteMetricsStore
from evaluation.ragas_runner import run_evaluation
from ingestion.chunking.semantic_chunker import semantic_chunk
from ingestion.jobs.watch_changes import process_change_event, scan_changed_files
from ingestion.parsers.html_parser import parse_html
from ingestion.parsers.pdf_parser import parse_pdf
from rag_graph.graph_builder import build_rag_graph
from rag_graph.prompts import load_prompts
from retrieval.models import (
    ChatResponse,
    EmbeddingResponse,
    ParsedDocument,
    RawDocument,
    RetrieveResult,
    RetrievedChunk,
    VisionResponse,
)
from shared.telemetry import ModelUsage, RAGLogEntry, StageLatency


def test_html_parser_strips_scripts_styles_and_extracts_title():
    raw_html = (
        b"<html><head><title>Pricing Guide</title>"
        b"<style>body { color: red; }</style>"
        b"<script>alert('xss')</script></head>"
        b"<body><h1>Overview</h1><p>Starter plan is $10 &amp; Pro is $50.</p></body></html>"
    )
    doc = RawDocument(
        doc_id="pricing.html",
        source="filesystem",
        uri="/docs/pricing.html",
        content=raw_html,
        metadata={"ext": ".html"},
        tenant_id="acme",
    )
    parsed = parse_html(doc)
    assert parsed is not None
    assert "alert" not in parsed.text
    assert "color: red" not in parsed.text
    assert "Overview" in parsed.text
    assert "Starter plan is $10 & Pro is $50." in parsed.text
    assert parsed.metadata["title"] == "Pricing Guide"


def test_pdf_page_markers_vision_fallback_and_chunk_page_propagation():
    fake_page_1 = MagicMock()
    fake_page_1.extract_text.return_value = "First page policy text."
    fake_page_1.images = []

    fake_img = MagicMock()
    fake_img.data = b"\x89PNG\r\n\x1a\nfake"
    fake_img.name = "scan.png"
    fake_page_2 = MagicMock()
    fake_page_2.extract_text.return_value = ""
    fake_page_2.images = [fake_img]

    fake_reader = MagicMock()
    fake_reader.pages = [fake_page_1, fake_page_2]

    fake_gw = MagicMock()
    fake_gw.analyze_image.return_value = VisionResponse(
        content="Scanned table: Q4 revenue 5M.",
        model="gemini-1.5-pro",
    )

    doc = RawDocument(
        doc_id="report.pdf",
        source="filesystem",
        uri="/docs/report.pdf",
        content=b"%PDF-1.4 dummy",
        metadata={"ext": ".pdf", "filename": "report.pdf"},
        tenant_id="acme",
    )

    with patch("ingestion.parsers.pdf_parser.PdfReader", return_value=fake_reader):
        parsed = parse_pdf(doc, llm_gateway=fake_gw)

    assert parsed.metadata["page_count"] == 2
    assert parsed.metadata["vision_fallback_pages"] == 1
    assert "[Page 1]" in parsed.text
    assert "[Page 2]" in parsed.text
    assert "Scanned table: Q4 revenue 5M." in parsed.text

    # Chunk with small max_chars so page 1 and page 2 land in separate chunks
    chunks = list(semantic_chunk(parsed, max_chars=40))
    pages = [c.metadata["page"] for c in chunks]
    assert 1 in pages and 2 in pages


def test_sqlite_metrics_store_dataset_builder_and_offline_eval(tmp_path: Path):
    db_path = tmp_path / "metrics.db"
    store = SQLiteMetricsStore(db_path=db_path)

    entry = RAGLogEntry(
        tenant_id="acme",
        user_id="u1",
        query="What is the refund window for alice@example.com?",
        retrieved_chunks=[{"text": "Customers have a 30 day refund window for all plans."}],
        final_answer="The refund window is 30 days for all plans.",
        latencies=[StageLatency(stage_name="retrieval", duration_ms=12.5)],
        models_used=[ModelUsage(stage="generation", model_name="gpt-4o")],
    )
    store.log_request(entry)
    store.update_feedback(entry.request_id, feedback=1, notes="Helpful for alice@example.com")

    entries = store.list_entries(tenant_id="acme", only_with_feedback=True)
    assert len(entries) == 1
    assert entries[0].user_feedback == 1
    assert entries[0].latencies[0].stage_name == "retrieval"
    assert entries[0].models_used[0].model_name == "gpt-4o"

    dataset_file = tmp_path / "eval.jsonl"
    samples = build_eval_dataset(store, dataset_file, tenant_id="acme", only_with_feedback=True)
    assert len(samples) == 1
    assert "alice@example.com" not in samples[0].question
    assert "alice@example.com" not in (samples[0].feedback_notes or "")

    report_file = tmp_path / "report.json"
    report = run_evaluation(dataset_file, output_path=report_file)
    assert report.sample_count == 1
    assert report.avg_faithfulness > 0.5
    assert report.avg_answer_relevance > 0.3
    assert report_file.exists()


def test_watch_changes_detects_diffs_and_processes_events(tmp_path: Path):
    known_hashes: dict[str, str] = {}
    f1 = tmp_path / "doc.md"
    f1.write_text("# Hello\n\nInitial version.", encoding="utf-8")

    events = scan_changed_files(tmp_path, known_hashes, tenant_id="acme")
    assert len(events) == 1 and events[0].event_type == "created"

    # No change -> no events
    assert scan_changed_files(tmp_path, known_hashes, tenant_id="acme") == []

    # Process created event
    emb = MagicMock()
    emb.embed.side_effect = lambda req: EmbeddingResponse(
        embeddings=[[0.1] * 4 for _ in req.texts], model="mock"
    )
    vec = MagicMock()
    count = process_change_event(
        event=events[0],
        llm_gateway=MagicMock(),
        embedding_client=emb,
        vector_client=vec,
    )
    assert count == 1
    assert vec.upsert.called

    # Modify file -> updated event
    f1.write_text("# Hello\n\nUpdated version.", encoding="utf-8")
    upd_events = scan_changed_files(tmp_path, known_hashes, tenant_id="acme")
    assert len(upd_events) == 1 and upd_events[0].event_type == "updated"

    # Remove file -> deleted event
    f1.unlink()
    del_events = scan_changed_files(tmp_path, known_hashes, tenant_id="acme")
    assert len(del_events) == 1 and del_events[0].event_type == "deleted"


def test_rag_graph_summarize_and_api_telemetry_recording(tmp_path: Path):
    reg = load_prompts()
    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = RetrieveResult(
        query_used="summarize policy",
        chunks=[
            RetrievedChunk(
                chunk_id="c1",
                doc_id="policy.pdf",
                text="All employees receive 20 PTO days per year.",
                metadata={"source": "policy.pdf", "page": 2},
                score=0.92,
                source="hybrid+rerank",
            )
        ],
        confidence=0.92,
        debug={},
    )

    fake_gw = MagicMock()

    def fake_chat(req, use_case=None, provider=None):
        if use_case == "intent_classification":
            # Route based on query keyword
            user_msg = req.messages[-1].content.lower()
            intent = "summarize" if "summarize" in user_msg else "qa"
            return ChatResponse(
                content=json.dumps({"intent": intent, "confidence": 0.95, "reasoning": "ok"}),
                raw={},
                model="gpt-4o-mini",
            )
        if use_case == "summarization":
            return ChatResponse(content="Employees receive 20 PTO days annually.", raw={}, model="gpt-4o")
        if use_case == "rag_answer":
            return ChatResponse(content="You get 20 PTO days per year [1].", raw={}, model="gpt-4o")
        if use_case == "self_check":
            return ChatResponse(
                content=json.dumps({"is_grounded": True, "reasoning": "grounded", "needs_rerun": False, "confidence": 0.99}),
                raw={},
                model="gpt-4o-mini",
            )
        return ChatResponse(content="PTO policy days per year", raw={}, model="gpt-4o-mini")

    fake_gw.chat.side_effect = fake_chat
    graph = build_rag_graph(fake_gw, fake_retriever, reg, max_retries=1)

    # 1. Summarize intent runs real retrieval + summarization
    sum_out = graph.invoke({"query": "Please summarize the PTO policy", "tenant_id": "acme"})
    assert sum_out["intent"] == "summarize"
    assert "20 PTO days" in sum_out["answer"]

    # 2. FastAPI /chat + /feedback persists real latencies & models_used into SQLiteMetricsStore
    sqlite_store = SQLiteMetricsStore(db_path=tmp_path / "api_metrics.db")
    app.dependency_overrides[get_rag_graph] = lambda: graph
    app.dependency_overrides[get_metrics_store] = lambda: sqlite_store

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/chat",
                json={"query": "How many PTO days do employees get?"},
                headers={"X-Tenant-Id": "acme", "X-User-Id": "u7"},
            )
            assert resp.status_code == 200
            req_id = resp.json()["request_id"]

            fb = client.post("/feedback", json={"request_id": req_id, "feedback": 1, "notes": "Accurate"})
            assert fb.status_code == 200

        saved = sqlite_store.list_entries(tenant_id="acme")
        assert len(saved) == 1
        stage_names = {l.stage_name for l in saved[0].latencies}
        assert {"total_request", "retrieval", "llm_generation"}.issubset(stage_names)
        assert any(m.model_name == "gpt-4o" for m in saved[0].models_used)
        assert saved[0].user_feedback == 1
    finally:
        app.dependency_overrides.clear()
