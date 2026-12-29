"""
Use LLM Gateway to create short summaries per chunk
"""

import json
from typing import Iterable

from retrieval.models import ParsedDocument, Chunk, ChatMessage, ChatRequest
from llm_gateway.router import LLMGateway


from rag_graph.prompts import prompt_registry

def add_summaries(
    chunks: Iterable[Chunk],
    llm_gateway: LLMGateway,
) -> Iterable[Chunk]:
    for chunk in chunks:
        # Load prompt from registry
        prompt_template = prompt_registry.get("summary_enrich")
        prompt = prompt_template.format(text=chunk.text)
        
        resp = llm_gateway.chat(
            ChatRequest(
                messages=[
                    ChatMessage(role="system", content="You summarize text for a retrieval system."),
                    ChatMessage(role="user", content=prompt),
                ]
            ),
            use_case="summarization",
        )
        md = dict(chunk.metadata)
        md["summary"] = resp.content.strip()
        chunk.metadata = md
        yield chunk


def summarize_chunk(
    chunk: Chunk,
    llm: LLMGateway,
) -> Chunk:
    prompt_template = prompt_registry.get("summary_enrich")
    prompt = prompt_template.format(text=chunk.text)

    messages = [
        ChatMessage(role="system", content="You summarize text for a retrieval system."),
        ChatMessage(role="user", content=prompt),
    ]

    resp = llm.chat(ChatRequest(messages=messages, temperature=0.0))

    try:
        summary_data = json.loads(resp.content)
        summary = summary_data.get("summary", "")
        if not summary:
            summary = chunk.text[:200]  # fallback
    except Exception:
        summary = chunk.text[:200]  # fallback

    chunk.summary = summary
    return chunk


def summarize_document(
    doc: ParsedDocument,
    llm: LLMGateway,
) -> ParsedDocument:
    prompt_template = prompt_registry.get("summary_enrich")
    prompt = prompt_template.format(text=doc.text)
    
    messages = [
        ChatMessage(role="system", content="You summarize text for a retrieval system."),
        ChatMessage(role="user", content=prompt),
    ]
    resp = llm.chat(ChatRequest(messages=messages, temperature=0.0))
    try:
        summary_data = json.loads(resp.content)
        summary = summary_data.get("summary", "")
        if not summary:
            summary = doc.text[:200]  # fallback
    except Exception:
        summary = doc.text[:200]  # fallback

    doc.metadata["summary"] = summary
    return doc