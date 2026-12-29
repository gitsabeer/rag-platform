from typing import Dict, List, Sequence, Union
from sentence_transformers import CrossEncoder

from retrieval.models import RetrievedChunk


class BGERerankerClient:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        pairs = [(query, text) for text in texts]
        scores = self.model.predict(pairs)
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        docs: List[Union[Dict, RetrievedChunk]],
    ) -> List[Union[Dict, RetrievedChunk]]:
        if not docs:
            return []

        texts = [
            d.text if isinstance(d, RetrievedChunk) else d["text"]
            for d in docs
        ]
        scores = self.score(query, texts)

        if isinstance(docs[0], RetrievedChunk):
            scored = []
            for chunk, score in zip(docs, scores):
                updated = chunk.model_copy(
                    update={"score": score, "source": "hybrid+rerank"}
                )
                scored.append(updated)
            return sorted(scored, key=lambda x: x.score, reverse=True)

        for d, s in zip(docs, scores):
            d["rerank_score"] = s
            d["score"] = s
        return sorted(docs, key=lambda x: x["rerank_score"], reverse=True)
