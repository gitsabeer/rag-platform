"""
Index text + metadata into BM25 search
""" 

from dataclasses import dataclass
from typing import Dict, Any, Iterable, List

from retrieval.models import Chunk
from retrieval.bm25_client import BM25Client


def index_bm25(
    chunks: Iterable[Chunk],
    bm25_client: BM25Client,
):
    for chunk in chunks:
        bm25_client.index(
            doc_id=chunk.chunk_id,
            text=chunk.text,
            metadata={
                **chunk.metadata,
                "doc_id": chunk.doc_id,
                "tenant_id": chunk.tenant_id,
                "visible_to": chunk.visible_to,
                "visibility": chunk.visibility,
                "order": chunk.order,
                "version": chunk.version,
            },
        )



@dataclass
class DocStore:
    doc_id: str
    text: str
    metadata: Dict[str, Any]


class BM25Indexer:
    def __init__(self, analyzer=None):
        self.docs: List[DocStore] = []
        self.bm25 = None
        self.analyzer = analyzer

    def add(self, chunk: Chunk):
        self.docs.append(
            DocStore(
                doc_id=chunk.chunk_id,
                text=chunk.text,
                metadata=chunk.metadata,
            )
        )

    def build(self):
        texts = [d.text for d in self.docs]
        self.bm25 = BM25Okapi(texts, tokenizer=self.analyzer)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        if not self.bm25:
            raise RuntimeError("BM25 index not built. Call build() first.")

        tokenized = self.bm25.tokenizer(query) if self.analyzer else query.split()
        scores = self.bm25.get_scores(tokenized)
        top_indices = scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            doc = self.docs[idx]
            results.append(
                {
                    "chunk_id": doc.doc_id,
                    "doc_id": doc.doc_id,
                    "text": doc.text,
                    "score": float(scores[idx]),
                    "metadata": {
                        **doc.metadata,
                        "tenant_id": doc.tenant_id,
                        "visible_to": doc.visible_to,
                        "visibility": doc.visibility,
                    },
                }
            )
        return results