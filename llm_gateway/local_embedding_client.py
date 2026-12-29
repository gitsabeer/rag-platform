from typing import List
from config.settings import global_config
from retrieval.models import EmbeddingRequest, EmbeddingResponse


class LocalEmbeddingClient:
    """
    Local embedding client supporting multiple libraries.
    """
    def __init__(self, library: str = None, model_name: str = None):
        self.library = library or global_config.local_embedding_library
        self.model_name = model_name or global_config.local_embedding_model
        
        if self.library == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        elif self.library == "fastembed":
            from fastembed import TextEmbedding
            self.model = TextEmbedding(model_name=self.model_name)
        else:
            raise ValueError(f"Unsupported local embedding library: {self.library}")

    def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        if self.library == "sentence-transformers":
            embeddings = self.model.encode(req.texts)
            results = [emb.tolist() for emb in embeddings]
        elif self.library == "fastembed":
            # FastEmbed's embed() returns a generator of numpy arrays
            embeddings = list(self.model.embed(req.texts))
            results = [emb.tolist() for emb in embeddings]
        
        return EmbeddingResponse(
            embeddings=results,
            raw=None,
            model=self.model_name
        )
