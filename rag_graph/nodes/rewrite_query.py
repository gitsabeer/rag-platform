from rag_graph.prompts import PromptRegistry
from retrieval.models import ChatMessage
from retrieval.models import ChatRequest
from typing import Any

from rag_graph.state import RAGState
from llm_gateway.router import LLMGateway

def rewrite_query_node(state: RAGState, llm_gateway: LLMGateway, prompt_registry: PromptRegistry) -> dict[str, Any]:
    """
    Rewrite the user query to improve retrieval quality.

    input : 
        query: str
    output : 
        rewritten_query: str
    """
    query = state.get("query", "")
    
    # Get the prompt template and format it
    # Note: query_rewrite() in registry likely returns the template content
    template = prompt_registry.query_rewrite()
    prompt_content = template.replace("{query}", query)

    try:
        result = llm_gateway.chat(ChatRequest(
            messages=[
                ChatMessage(role="user", content=prompt_content)
            ]
        ))
        
        rewritten_query = result.content.strip()
        
        # If the LLM failed to produce a query or returned empty, fallback to original
        if not rewritten_query:
            rewritten_query = query
            
    except Exception as e:
        print(f"Error in rewrite_query_node: {e}")
        rewritten_query = query

    return {"rewritten_query": rewritten_query}
