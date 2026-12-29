from rag_graph.prompts import PromptRegistry
from typing import Dict, Any, List

from rag_graph.state import RAGState
from retrieval.models import Citation
from shared.memory import format_history

def build_prompt_nodev1(state: RAGState, prompt_registry: PromptRegistry) -> dict:
    template = prompt_registry.context_fusion(tenant_id=state.get("tenant_id"))

    context_blocks = "\n\n".join(
        f"[{i}] {c['text']}" for i, c in enumerate(state["retrieved_chunks"])
    )

    prompt = template.format(
        query=state["query"],
        context_blocks=context_blocks,
    )

    return {"prompt": prompt}

def build_prompt_node(state: RAGState, prompt_registry: PromptRegistry) -> Dict[str, Any]:
    """
    Builds the final prompt using the retrieved chunks and query.
    ... (docstring omitted for brevity) ...
    """
    query = state.get("query", "")
    retrieved_chunks = state.get("retrieved_chunks", [])
    intent = state.get("intent", "qa")
    tenant_id = state.get("tenant_id")
    
    try:
        citation_blocks: List[str] = []
        citations: List[Citation] = []
        citations_map: Dict[str, Dict[str, Any]] = {}
        citation_id_counter = 1
        
        for chunk in retrieved_chunks:
            chunk_id = f"doc_{citation_id_counter}"
            citation_id_counter += 1
            
            # Create citation object
            citation = Citation(
                chunk_id=chunk_id,
                source=chunk.get("metadata", {}).get("source", "unknown"),
                page=chunk.get("metadata", {}).get("page", 1),
                offset=chunk.get("metadata", {}).get("offset", 0)
            )
            citations.append(citation)
            
            # Add citation block for the prompt
            citation_block = (
                f"[DOCUMENT {citation_id_counter-1}]"
                f"\nSource: {citation.source}"
                f"\nPage: {citation.page}"
                f"\nText: {chunk.get('page_content', chunk.get('text', ''))}\n"
            )
            citation_blocks.append(citation_block)
            
            # Add to map for final output
            citations_map[citation_block] = {
                "source": citation.source,
                "page": citation.page
            }
        
        context_blocks = "\n".join(citation_blocks)
        
        # Use the registry to get the appropriate template
        if intent == "summarize":
            template = prompt_registry.summary_enrich(tenant_id=tenant_id)
            prompt = template.format(text=context_blocks)
        else:
            template = prompt_registry.context_fusion(tenant_id=tenant_id)
            prompt = template.format(
                query=query,
                context_blocks=context_blocks,
            )

        chat_history = state.get("chat_history") or []
        if chat_history:
            history_text = format_history(chat_history)
            if history_text:
                prompt = f"Conversation History:\n{history_text}\n\n{prompt}"

        return {
            "prompt": prompt,
            "context_blocks": citation_blocks,
            "citations": [c.model_dump() for c in citations],
            "citations_map": citations_map,
        }
    except Exception:
        # Fallback if something goes wrong
        prompt = f"Answer this question: {query}"
        return {
            "prompt": prompt,
            "context_blocks": [],
            "citations": [],
            "citations_map": {},
        }
