from typing import Any, Dict, List, Optional
from opensearchpy import OpenSearch, helpers
from config.settings import global_config

from retrieval.base import BaseRetrievalClient
from shared.logger_util import get_logger

logger = get_logger(__name__)

class OpenSearchClient(BaseRetrievalClient):
    """
    Unified OpenSearch client for both Vector and BM25 search.
    """

    def __init__(
        self,
        index_name: str | None = None,
        client: Optional[OpenSearch] = None,
        embedding_dimension: Optional[int] = None,
    ):
        idx = index_name or global_config.index_name
        self.index_name = idx.lower()
        self.embedding_dimension = (
            embedding_dimension or global_config.resolved_embedding_dimension
        )
        if client:
            self.client = client
        else:
            use_ssl = global_config.opensearch_url.startswith("https")
            verify_certs = global_config.opensearch_verify_certs if use_ssl else False
            self.client = OpenSearch(
                hosts=[global_config.opensearch_url],
                http_auth=(global_config.opensearch_user, global_config.opensearch_password),
                use_ssl=use_ssl,
                verify_certs=verify_certs,
                ssl_assert_hostname=verify_certs,
                ssl_show_warn=verify_certs,
            )
        self._ensure_index()

    def _ensure_index(self):
        if not self.client.indices.exists(index=self.index_name):
            # If it's the metadata index, we don't need KNN/embeddings
            if "metadata" in self.index_name:
                settings = {
                    "mappings": {
                        "properties": {
                            "id": {"type": "keyword"},
                            "doc_id": {"type": "keyword"},
                            "tenant_id": {"type": "keyword"},
                            "visibility": {"type": "keyword"},
                            "visible_to": {"type": "keyword"},
                            "order": {"type": "integer"},
                            "version": {"type": "keyword"},
                        }
                    }
                }
            else:
                # Standard RAG Chunk index with KNN
                settings = {
                    "settings": {
                        "index": {
                            "knn": True,
                            "knn.algo_param.ef_search": 100
                        }
                    },
                    "mappings": {
                        "properties": {
                            "embedding": {
                                "type": "knn_vector",
                                "dimension": self.embedding_dimension,
                                "method": {
                                    "name": "hnsw",
                                    "space_type": global_config.opensearch_knn_space_type,
                                    "engine": global_config.opensearch_knn_engine,
                                    "parameters": {
                                        "ef_construction": 128,
                                        "m": 16
                                    }
                                }
                            },
                            "text": {"type": "text"},
                            "doc_id": {"type": "keyword"},
                            "tenant_id": {"type": "keyword"},
                            "visibility": {"type": "keyword"},
                            "visible_to": {"type": "keyword"},
                            "order": {"type": "integer"},
                            "version": {"type": "keyword"},
                            "metadata": {"type": "object", "enabled": True}
                        }
                    }
                }
            self.client.indices.create(index=self.index_name, body=settings)

    @staticmethod
    def _normalize_hit_metadata(source: Dict[str, Any]) -> Dict[str, Any]:
        raw_meta = source.get("metadata", {})
        if isinstance(raw_meta, str):
            try:
                import json
                parsed = json.loads(raw_meta)
                raw_meta = parsed if isinstance(parsed, dict) else {}
            except Exception:
                raw_meta = {}
        elif not isinstance(raw_meta, dict):
            raw_meta = {}

        return {
            **raw_meta,
            "doc_id": source.get("doc_id", ""),
            "tenant_id": source.get("tenant_id", "default"),
            "visibility": source.get("visibility", "tenant"),
            "visible_to": source.get("visible_to", []),
            "order": source.get("order", 0),
            "version": source.get("version", "v1"),
        }

    # ---------------------------------------------------------
    # SEARCH (Unified)
    # ---------------------------------------------------------
    def search(
        self, 
        query_or_embedding: str | List[float], 
        k: int, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if isinstance(query_or_embedding, (list, tuple)):
            return self.search_vector(query_or_embedding, k, filters)
        else:
            return self.search_bm25(query_or_embedding, k, filters)

    def search_vector(
        self, 
        embedding: List[float], 
        k: int, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        logger.info(f"OpenSearch vector searching for k={k}...")
        
        query = {
            "size": k,
            "query": {
                "bool": {
                    "must": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": embedding,
                                    "k": k
                                }
                            }
                        }
                    ],
                    "filter": self._convert_filters(filters)
                }
            }
        }

        response = self.client.search(index=self.index_name, body=query)
        
        hits = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            hits.append({
                "chunk_id": hit["_id"],
                "doc_id": source.get("doc_id", ""),
                "text": source.get("text", ""),
                "metadata": self._normalize_hit_metadata(source),
                "score": float(hit["_score"]),
                "source": "opensearch_vector"
            })
            
        return hits

    def search_bm25(
        self, 
        query: str, 
        k: int, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        logger.info(f"OpenSearch BM25 searching for: {query}")
        
        body = {
            "size": k,
            "query": {
                "bool": {
                    "must": [{"match": {"text": query}}],
                    "filter": self._convert_filters(filters),
                }
            }
        }

        resp = self.client.search(index=self.index_name, body=body)

        hits = []
        for h in resp["hits"]["hits"]:
            src = h["_source"]
            hits.append({
                "chunk_id": h["_id"],
                "doc_id": src.get("doc_id", ""),
                "text": src.get("text", ""),
                "metadata": self._normalize_hit_metadata(src),
                "score": float(h["_score"]),
                "source": "opensearch_bm25"
            })

        return hits

    # ---------------------------------------------------------
    # INDEX / UPSERT
    # ---------------------------------------------------------
    def upsert(self, records: List[Dict[str, Any]]):
        """
        Used by VectorClient. Expects embeddings.
        """
        logger.info(f"OpenSearch upserting {len(records)} records into {self.index_name}...")
        actions = []
        for rec in records:
            embedding = rec["embedding"]
            if len(embedding) != self.embedding_dimension:
                raise ValueError(
                    f"Embedding dimension mismatch for record '{rec['id']}': "
                    f"got {len(embedding)}, expected {self.embedding_dimension} "
                    f"for index '{self.index_name}'. Set EMBEDDING_DIMENSION or recreate the index."
                )
            meta = rec.get("metadata", {}) if isinstance(rec.get("metadata"), dict) else {}
            reserved = {"tenant_id", "visibility", "visible_to", "order", "version"}
            doc = {
                "embedding": embedding,
                "text": rec["text"],
                "doc_id": rec["doc_id"],
                "tenant_id": meta.get("tenant_id", "default"),
                "visibility": meta.get("visibility", "tenant"),
                "visible_to": meta.get("visible_to", []),
                "order": meta.get("order", 0),
                "version": meta.get("version", "v1"),
                "metadata": {k: v for k, v in meta.items() if k not in reserved},
            }
            actions.append({
                "_index": self.index_name,
                "_id": rec["id"],
                "_source": doc
            })
        helpers.bulk(self.client, actions)

    def index(self, doc_id: str, text: str, metadata: Dict[str, Any]):
        body = {
            "text": text,
            "metadata": metadata,
            "doc_id": metadata.get("doc_id"),
            "tenant_id": metadata.get("tenant_id"),
            "visibility": metadata.get("visibility"),
            "visible_to": metadata.get("visible_to"),
            "order": metadata.get("order"),
            "version": metadata.get("version"),
        }

        self.client.index(
            index=self.index_name,
            id=doc_id,
            body=body,
            refresh="false",
        )

    def bulk_index(self, items: List[Dict[str, Any]]):
        actions = []
        for item in items:
            body = {
                "text": item["text"],
                "metadata": item["metadata"],
                "doc_id": item["metadata"].get("doc_id"),
                "tenant_id": item["metadata"].get("tenant_id"),
                "visibility": item["metadata"].get("visibility"),
                "visible_to": item["metadata"].get("visible_to"),
                "order": item["metadata"].get("order"),
                "version": item["metadata"].get("version"),
            }

            actions.append({
                "_op_type": "index",
                "_index": self.index_name,
                "_id": item["id"],
                "_source": body,
            })

        helpers.bulk(self.client, actions, refresh=False)

    def metadata_index(self, doc_id: str, metadata: Dict[str, Any]):
        self.client.index(
            index=self.index_name,
            id=doc_id,
            body=metadata,
            refresh="false",
        )

    def metadata_bulk_index(self, items: List[Dict[str, Any]]):
        actions = []
        for item in items:
            actions.append({
                "_op_type": "index",
                "_index": self.index_name,
                "_id": item["id"],
                "_source": item,
            })
        helpers.bulk(self.client, actions, refresh=False)

    # ---------------------------------------------------------
    # FILTER CONVERSION
    # ---------------------------------------------------------
    def _convert_filters(self, filters: Optional[Dict[str, Any]]):
        if not filters:
            return []

        def convert(f):
            clauses = []

            for key, value in f.items():
                if value is None:
                    continue
                if key == "$or":
                    sub = [c for c in (convert(x) for x in value) if c]
                    if sub:
                        clauses.append({
                            "bool": {
                                "should": sub,
                                "minimum_should_match": 1,
                            }
                        })
                    continue
                if key == "$and":
                    sub = [c for c in (convert(x) for x in value) if c]
                    if sub:
                        clauses.append({"bool": {"must": sub}})
                    continue

                if isinstance(value, dict) and "$in" in value:
                    vals = [v for v in value["$in"] if v is not None]
                    if vals:
                        clauses.append({"terms": {key: vals}})
                elif isinstance(value, list):
                    vals = [v for v in value if v is not None]
                    if vals:
                        clauses.append({"terms": {key: vals}})
                else:
                    clauses.append({"term": {key: value}})

            if not clauses:
                return None
            if len(clauses) == 1:
                return clauses[0]

            return {"bool": {"must": clauses}}

        res = convert(filters)
        return [res] if res else []
