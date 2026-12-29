import sys
from unittest.mock import MagicMock

# Mock heavy libraries before importing anything else
sys.modules["sentence_transformers"] = MagicMock()
sys.modules["fastembed"] = MagicMock()
sys.modules["google.generativeai"] = MagicMock()

from config.settings import global_config
from llm_gateway.router import LLMGateway
from llm_gateway.openai_client import OpenAIClient
from llm_gateway.gemini_client import GeminiClient
from llm_gateway.local_client import LocalClient
from retrieval.hybrid_retriever import HybridRetriever
from rag_graph.graph_builder import build_rag_graph
from rag_graph.prompts import load_prompts

def generate_visualization():
    # 1. Initialize dummy dependencies for the graph
    openai_client = MagicMock(spec=OpenAIClient)
    gemini_client = MagicMock(spec=GeminiClient)
    local_client = MagicMock(spec=LocalClient)
    
    gateway = MagicMock(spec=LLMGateway)
    retriever = MagicMock(spec=HybridRetriever)
    prompts = MagicMock(spec=load_prompts())
    
    # 2. Build the graph
    # We use the real build_rag_graph but with mocked dependencies
    app = build_rag_graph(
        llm_gateway=gateway,
        retriever=retriever,
        prompt_registry=prompts,
        max_retries=2
    )
    
    # 3. Generate Mermaid
    mermaid_code = app.get_graph().draw_mermaid()
    print("\n--- MERMAID GRAPH START ---")
    print(mermaid_code)
    print("--- MERMAID GRAPH END ---\n")
    print("Copy the text between the markers and paste it into https://mermaid.live/ to view your workflow!")

if __name__ == "__main__":
    generate_visualization()
