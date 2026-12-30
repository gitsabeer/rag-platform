# `rag_graph` — LangGraph Agentic RAG Orchestrator

The `rag_graph` module implements the stateful, agentic RAG workflow using **LangGraph** (`StateGraph`). It classifies user intent, rewrites queries for better recall, retrieves and fuses grounded context with citation tracking, generates answers, validates grounding via a JSON LLM self-check, runs a bounded query-refinement fallback loop, and supports grounded summarization and pluggable tool execution.

---

## Workflow Graph

```mermaid
flowchart TD
    START([Start]) --> classify_intent

    classify_intent -- "intent: qa / search" --> rewrite_query
    classify_intent -- "intent: summarize" --> summarize["summarize<br/>(retrieve + LLM summary)"]
    classify_intent -- "intent: tool" --> tool_use["tool_use<br/>(pluggable tool registry)"]

    summarize --> END_NODE([END])
    tool_use --> END_NODE

    rewrite_query --> select_strategy["select_strategy<br/>(hybrid | vector | bm25 | multi_hop)"]
    select_strategy -- "hybrid / vector / bm25" --> retrieve_context
    select_strategy -- "multi_hop" --> multi_step_retrieve["multi_step_retrieve<br/>(plan -> retrieve -> reason -> refine)"]
    retrieve_context -- "low confidence / no chunks" --> confidence_gate["confidence_gate<br/>(abstain or fallback tool)"]
    multi_step_retrieve -- "low confidence / no chunks" --> confidence_gate
    confidence_gate --> END_NODE
    retrieve_context -- "confidence >= threshold" --> build_prompt
    multi_step_retrieve -- "confidence >= threshold" --> build_prompt
    build_prompt --> generate_answer
    generate_answer --> self_check

    self_check -- "not needs_rerun OR fallback_count >= max_retries" --> END_NODE
    self_check -- "needs_rerun AND fallback_count < max_retries" --> fallback

    fallback -- "fallback_count <= max_retries" --> retrieve_context
    fallback -- "retries exhausted" --> END_NODE
```

> Regenerate the live LangGraph Mermaid diagram at any time via `python scratch/visualize_graph.py`.

---

## Directory Structure

```text
rag_graph/
├── graph_builder.py       # build_rag_graph() — wires nodes, bounded retry edges, summarize & tool_use
├── state.py               # RAGState TypedDict flowing between graph nodes
├── nodes/
│   ├── __init__.py        # Re-exports all node functions
│   ├── classify_intent.py # Classifies intent (qa | search | summarize | tool) via JSON parsing
│   ├── rewrite_query.py   # Expands/disambiguates user query for retrieval
│   ├── retrieve_context.py# Calls HybridRetriever with tenant/ACL state & records retrieval latency
│   ├── build_prompt.py    # Formats [DOCUMENT N] citation blocks, citations list, and fused prompt
│   ├── generate_answer.py # Generates grounded answer via LLMGateway & records generation latency/model
│   ├── self_check.py      # Evaluates grounding -> dict state update (self_check_passed, needs_rerun, reasoning)
│   └── fallback_logic.py  # Refines query using failure reasoning & increments fallback_count
└── prompts/
    ├── __init__.py        # load_prompts(), pre-loaded global prompt_registry, convenience exports
    ├── registry.py        # PromptRegistry (versioning, tenant overrides, typed accessors)
    ├── store.py           # PromptStore base interface & InMemoryPromptStore (list_available, get_versions)
    └── templates/         # Versioned .txt prompt templates (*_v1.txt)
```

---

## Graph State (`state.py`)

`RAGState` (`TypedDict`, `total=False`) carries typed data across nodes:

| Key | Type | Written By | Description |
| :--- | :--- | :--- | :--- |
| `query` | `str` | Caller | Original user query. |
| `tenant_id`, `user_id`, `user_groups` | `Optional[str]` / `List[str]` | Caller | Multi-tenant identity and ACL group memberships. |
| `filters`, `top_k` | `Dict[str, Any]` / `int` | Caller | Additional retrieval filters and top-K override. |
| `intent`, `intent_reasoning`, `intent_confidence` | `str` / `str` / `float` | `classify_intent` | Classified intent (`qa`, `search`, `summarize`, `tool`), rationale, and confidence. |
| `rewritten_query` | `str` | `rewrite_query`, `fallback` | Retrieval-optimized query. |
| `search_strategy`, `strategy_reasoning` | `str` / `str` | `select_strategy` | Selected search mode (`hybrid`, `vector`, `bm25`, or `multi_hop`) and rationale. |
| `plan`, `agent_steps` | `List[str]` / `List[Dict]` | `multi_step_retrieve` | Decomposed sub-queries and per-hop execution/refinement telemetry. |
| `retrieved_chunks`, `retrieval_confidence`, `confidence_gated` | `List[Dict]` / `float` / `bool` | `retrieve_context`, `confidence_gate` | Filtered `RetrievedChunk` dicts, retrieval confidence score, and whether confidence gating triggered. |
| `prompt`, `context_blocks`, `citations`, `citations_map` | `str` / `List` / `Dict` | `build_prompt` | Final prompt with numbered `[DOCUMENT N]` blocks and citation metadata. |
| `answer`, `raw_completion` | `str` / `Any` | `generate_answer`, `summarize`, `tool_use` | Generated response and raw LLM gateway response object. |
| `self_check_passed`, `needs_rerun`, `reasoning`, `self_check_confidence` | `bool` / `bool` / `str` / `float` | `self_check` | Grounding evaluation results driving the fallback loop. |
| `fallback_count` | `int` | `fallback` | Bounded retry counter incremented on every fallback pass. |
| `debug` | `Dict[str, Any]` | Multiple nodes | Retrieval diagnostics, fallback reasoning, `stage_latencies`, and `models_used`. |

---

## Graph Nodes (`nodes/` & `graph_builder.py`)

1. **`classify_intent_node`** — Prompts the LLM with `intent_classifier` (`use_case="intent_classification"`) and safely extracts JSON `{intent, confidence, reasoning}`. Defaults to `"qa"` on parse error.
2. **`rewrite_query_node`** — Preserves exact user wording and acronyms on standalone first-turn queries (saving an LLM call); runs history-aware coreference rewriting via `query_rewrite` when `chat_history` is present.
3. **`select_strategy_node`** — Deterministically selects the optimal search strategy (`bm25` for exact codes/quotes, `vector` for broad conceptual questions, `multi_hop` for comparative/multi-question prompts, `hybrid` default) with zero extra LLM calls.
4. **`retrieve_context_node` / `multi_step_retrieve_node`** — Executes single-hop (`hybrid` / `vector` / `bm25`) or multi-step agentic (`plan → retrieve → reason → refine`) retrieval, merging deduplicated chunks across hops and recording retrieval latency.
4. **`confidence_gate` (`should_gate_confidence`)** — Short-circuits generation when `ENABLE_CONFIDENCE_GATE=true` and `retrieval_confidence < MIN_RETRIEVAL_CONFIDENCE` (or no chunks survive filtering), returning `"Not found in the provided context."` (or invoking an optional `low_confidence_fallback` tool) without wasting LLM calls.
5. **`build_prompt_node`** — Formats `[DOCUMENT N]` citation blocks (preserving accurate `source` and `page` metadata), returns serialized `citations`, and formats `context_fusion` (or `summary_enrich` when `intent == "summarize"`).
6. **`generate_answer_node`** — Wraps `llm_gateway.chat(..., use_case="rag_answer")` with `trace_stage("llm_generation")` and records latency and model name in `debug`.
7. **`self_check_node`** — Evaluates grounding via `self_check_system` + `self_check` (aligned JSON format, with `"yes"`/`"no"` fallback) and returns a `dict` state update.
8. **`fallback_logic_node`** — Refines the query using failure `reasoning` and increments `fallback_count`, guaranteeing termination at `max_retries`.
9. **`_summarize_node` / `_tool_use_node`** — Executes real retrieval + confidence gating + grounded summarization for `"summarize"` intent, and invokes registered handlers from `build_rag_graph(..., tools=...)` for `"tool"` intent.

---

## Prompt Management (`prompts/`)

`load_prompts()` populates an `InMemoryPromptStore` from `prompts/templates/` and returns a `PromptRegistry` supporting **versioning** (`v1`, `v2`, ...), `list_available()`, `get_versions()`, and **per-tenant overrides** (`tenant_id`).

### Available Templates (`prompts/templates/`)

| Registry Key | Template File | Purpose |
| :--- | :--- | :--- |
| `rag_core` | `rag_core_v1.txt` | System instructions enforcing grounded answers, inline `[index]` citations, and explicit refusal when unsupported. |
| `context_fusion` | `context_fusion_v1.txt` | Formats `{query}` and `{context_blocks}` for grounded answer generation. |
| `intent_classifier` | `intent_classifier_v1.txt` | JSON intent classification (`qa`, `summarize`, `search`, `tool`). |
| `query_rewrite` | `query_rewrite_v1.txt` | Query expansion and disambiguation for retrieval. |
| `self_check` | `self_check_v1.txt` | User prompt supplying `{query}`, `{answer}`, and `{context_blocks}` for JSON grounding verification. |
| `self_check_system` | `self_check_syste_v1.txt` | System prompt requesting JSON `{is_grounded, reasoning, needs_rerun, confidence}`. |
| `fall_back` | `fall_back_v1.txt` | Supplies original `{query}` and `{reasoning}` to refine a failed retrieval attempt. |
| `fall_back_system` | `fall_back_system_v1.txt` | System prompt returning JSON `{rewritten_query, reasoning}`. |
| `citation_normalize` | `citation_normalize_v1.txt` | Post-processing instructions to clean, order, and merge inline `[index]` citations. |
| `summary_enrich` | `summary_enrich_v1.txt` | Generates 1–2 sentence chunk/document summaries during ingestion and summarize flows. |
| `image_extract` | `image_extract_v1.txt` | Extracts visible text, Markdown tables, and chart/diagram descriptions from images via Vision LLM. |
| *(unregistered)* | `metadata_enrichment_v1.txt` | Extracts a short title (max 8 words) for a document section. |

---

## Remaining TODOs

- Add retrieval confidence gating between `retrieve_context` and `build_prompt` to skip generation or trigger web/fallback search on very low confidence.
- Wire `citation_normalize` as an optional post-generation formatting node.
