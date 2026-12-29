# `rag_graph` — LangGraph Agentic RAG Orchestrator

The `rag_graph` module implements the stateful, agentic RAG workflow using **LangGraph** (`StateGraph`). It classifies user intent, rewrites queries for better recall, retrieves and fuses grounded context with citation tracking, generates answers, validates grounding via an LLM self-check, and runs a bounded query-refinement fallback loop when grounding fails.

---

## Workflow Graph

```mermaid
flowchart TD
    START([Start]) --> classify_intent

    classify_intent -- "intent: qa / search" --> rewrite_query
    classify_intent -- "intent: summarize" --> summarize["summarize (placeholder)"]
    classify_intent -- "intent: tool" --> tool_use["tool_use (placeholder)"]

    summarize --> END_NODE([END])
    tool_use --> END_NODE

    rewrite_query --> retrieve_context
    retrieve_context --> build_prompt
    build_prompt --> generate_answer
    generate_answer --> self_check

    self_check -- "needs_rerun == False" --> END_NODE
    self_check -- "needs_rerun == True" --> fallback

    fallback -- "fallback_count < max_retries" --> retrieve_context
    fallback -- "retries exhausted" --> generate_answer
```

> You can regenerate the live LangGraph Mermaid representation at any time by running `python scratch/visualize_graph.py`.

---

## Directory Structure

```text
rag_graph/
├── graph_builder.py       # build_rag_graph() — wires nodes, edges, and compiles StateGraph
├── state.py               # RAGState TypedDict flowing between graph nodes
├── nodes/
│   ├── __init__.py        # Re-exports all node functions
│   ├── classify_intent.py # Classifies intent (qa | search | summarize | tool)
│   ├── rewrite_query.py   # Expands/disambiguates user query for retrieval
│   ├── retrieve_context.py# Calls HybridRetriever with tenant/ACL state
│   ├── build_prompt.py    # Formats [DOCUMENT N] citation blocks and fuses prompt template
│   ├── generate_answer.py # Generates grounded answer via LLMGateway
│   ├── self_check.py      # Evaluates answer grounding -> SelfCheckResponse
│   └── fallback_logic.py  # Refines query using failure reasoning on retry
└── prompts/
    ├── __init__.py        # load_prompts(), pre-loaded global prompt_registry, convenience exports
    ├── registry.py        # PromptRegistry (versioning, tenant overrides, typed accessors)
    ├── store.py           # PromptStore base interface & InMemoryPromptStore
    └── templates/         # Versioned .txt prompt templates (*_v1.txt)
```

---

## Graph State (`state.py`)

`RAGState` (`TypedDict`, `total=False`) carries data across nodes:

| Key | Type | Written By | Description |
| :--- | :--- | :--- | :--- |
| `query` | `str` | Caller | Original user query. |
| `intent` | `str` | `classify_intent` | Classified intent: `"qa"`, `"search"`, `"summarize"`, or `"tool"`. |
| `intent_reasoning` | `str` | `classify_intent` | Classifier rationale. |
| `intent_confidence` | `float` | `classify_intent` | Classifier confidence (`0.0`–`1.0`). |
| `rewritten_query` | `str` | `rewrite_query`, `fallback` | Retrieval-optimized query. |
| `retrieved_chunks` | `List[Dict[str, Any]]` | `retrieve_context` | Serialized `RetrievedChunk` dicts. |
| `retrieval_confidence` | `float` | `retrieve_context` | Heuristic retrieval confidence score. |
| `prompt` | `str` | `build_prompt` | Final user prompt with numbered citation blocks. |
| `answer` | `str` | `generate_answer` | Generated final response. |
| `citations` | `List[Dict[str, Any]]` | `build_prompt` | Citation metadata (also tracks `context_blocks` and `citations_map`). |
| `self_check_passed` | `bool` | `self_check` | Grounding validation flag. |
| `needs_rerun` | `bool` | `self_check` | Triggers fallback query refinement when `True`. |
| `debug` | `Dict[str, Any]` | Multiple nodes | Diagnostic metadata from retrieval and fallback steps. |

---

## Graph Nodes (`nodes/`)

1. **`classify_intent_node`** — Prompts the LLM with `intent_classifier` to output JSON `{intent, confidence, reasoning}`. Defaults to `"qa"` on error.
2. **`rewrite_query_node`** — Uses `query_rewrite` to expand abbreviations and add retrieval keywords without altering intent. Falls back to the original query on failure.
3. **`retrieve_context_node`** — Builds a `RetrieveRequest` (preferring `rewritten_query`, passing `tenant_id`, `user_id`, `user_groups`, `filters`, and `top_k`) and invokes `HybridRetriever.retrieve()`.
4. **`build_prompt_node`** — Wraps each retrieved chunk in a `[DOCUMENT N]` block with `Source`, `Page`, and `Text`, builds a `citations_map`, and formats `context_fusion` (or `summarizer` for summarize intent).
5. **`generate_answer_node`** — Calls `llm_gateway.chat()` with `rag_core` as the system prompt and the fused `prompt` as the user message.
6. **`self_check_node`** — Evaluates whether `answer` is fully supported by `retrieved_chunks` using `self_check_system` and `self_check`, returning a `SelfCheckResponse(is_grounded, reasoning, needs_rerun, confidence)`.
7. **`fallback_logic_node`** — When `needs_rerun` is `True`, invokes `fall_back_system` and `fall_back` with the original query and failure `reasoning` to produce a refined `rewritten_query` for another retrieval pass.

---

## Prompt Management (`prompts/`)

`load_prompts()` populates an `InMemoryPromptStore` from `prompts/templates/` and returns a `PromptRegistry` supporting **versioning** (`v1`, `v2`, ...) and **per-tenant overrides** (`tenant_id`).

### Available Templates (`prompts/templates/`)

| Registry Key | Template File | Purpose |
| :--- | :--- | :--- |
| `rag_core` | `rag_core_v1.txt` | System instructions enforcing grounded answers, inline `[index]` citations, and explicit refusal when unsupported. |
| `context_fusion` | `context_fusion_v1.txt` | Formats `{query}` and `{context_blocks}` for grounded answer generation. |
| `intent_classifier` | `intent_classifier_v1.txt` | JSON intent classification (`qa`, `summarize`, `search`, `tool`). |
| `query_rewrite` | `query_rewrite_v1.txt` | Query expansion and disambiguation for retrieval. |
| `self_check` | `self_check_v1.txt` | User prompt supplying `{query}`, `{answer}`, and `{context_blocks}` for grounding verification. |
| `self_check_system` | `self_check_syste_v1.txt` | System prompt requesting JSON `{is_grounded, reasoning, needs_rerun, confidence}`. |
| `fall_back` | `fall_back_v1.txt` | Supplies original `{query}` and `{reasoning}` to refine a failed retrieval attempt. |
| `fall_back_system` | `fall_back_system_v1.txt` | System prompt returning JSON `{rewritten_query, reasoning}`. |
| `citation_normalize` | `citation_normalize_v1.txt` | Post-processing instructions to clean, order, and merge inline `[index]` citations. |
| `summary_enrich` | `summary_enrich_v1.txt` | Generates 1–2 sentence chunk/document summaries (max 200 chars) during ingestion. |
| `image_extract` | `image_extract_v1.txt` | Extracts visible text, Markdown tables, and chart/diagram descriptions from images via Vision LLM. |
| *(unregistered)* | `metadata_enrichment_v1.txt` | Extracts a short title (max 8 words) for a document section. |

---

## Known Notes & TODOs

- Implement full `summarize` and `tool_use` subgraphs (currently placeholder nodes returning static messages).
- Ensure `fallback_logic_node` increments `fallback_count` in `RAGState` and `self_check_node` returns a `dict` update (e.g., `check_result.model_dump()`) so LangGraph merges `needs_rerun` and `reasoning` into state cleanly.
- Add `tenant_id`, `user_id`, `user_groups`, `filters`, `top_k`, `fallback_count`, and `context_blocks` keys to `RAGState` for strict typing.
- Implement retrieval confidence gating between `retrieve_context` and `build_prompt` (noted as a `TODO` in `graph_builder.py`).
