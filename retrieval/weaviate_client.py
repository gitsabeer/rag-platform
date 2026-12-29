import json
import weaviate
import weaviate.classes as wvc
from typing import Any, Dict, List, Optional

from config.settings import global_config
from retrieval.base import BaseRetrievalClient
from retrieval.models import RAGChunk
from shared.logger_util import get_logger

logger = get_logger(__name__)


def _parse_metadata(raw_meta: Any) -> Dict[str, Any]:
    if isinstance(raw_meta, dict):
        return dict(raw_meta)
    if isinstance(raw_meta, str) and raw_meta.strip():
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


class WeaviateClient(BaseRetrievalClient):
    """
    Unified Weaviate v4 client for both Vector and BM25 search.
    Supports:
      - vector search (near_vector)
      - BM25 search
      - structured JSON metadata
      - recursive ACL + tenant filtering ($or, $and, $in)
    """

    def __init__(self, index_name: str | None = None, client: Optional[Any] = None):
        self.index_name = index_name or global_config.index_name

        if client is not None:
            self.client = client
        elif global_config.weaviate_api_key:
            self.client = weaviate.connect_to_weaviate_cloud(
                cluster_url=global_config.weaviate_url,
                auth_credentials=weaviate.auth.AuthApiKey(global_config.weaviate_api_key),
            )
        else:
            self.client = weaviate.connect_to_local(
                host=global_config.weaviate_host,
                port=global_config.weaviate_port,
                grpc_port=global_config.weaviate_grpc_port,
            )

        if not self.client.collections.exists(self.index_name):
            self.client.collections.create(
                name=self.index_name,
                vectorizer_config=wvc.config.Configure.Vectorizer.none(),
                properties=[
                    wvc.config.Property(name="text", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="doc_id", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="tenant_id", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="visibility", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="visible_to", data_type=wvc.config.DataType.TEXT_ARRAY),
                    wvc.config.Property(name="metadata", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="order", data_type=wvc.config.DataType.INT),
                    wvc.config.Property(name="version", data_type=wvc.config.DataType.TEXT),
                ],
            )

    def upsert(self, records: List[Dict[str, Any]]):
        """
        Upserts chunk records into Weaviate using the v4 dynamic batch API.
        """
        logger.info(f"Weaviate upserting {len(records)} records into {self.index_name}...")
        collection = self.client.collections.get(self.index_name)

        reserved_keys = {"tenant_id", "visibility", "visible_to", "order", "version"}
        with collection.batch.dynamic() as batch:
            for rec in records:
                meta = rec.get("metadata", {}) if isinstance(rec.get("metadata"), dict) else {}
                extra_meta = {k: v for k, v in meta.items() if k not in reserved_keys}

                rag_chunk = RAGChunk(
                    text=rec.get("text", ""),
                    doc_id=rec.get("doc_id", ""),
                    tenant_id=meta.get("tenant_id", "default"),
                    visibility=meta.get("visibility", "tenant"),
                    visible_to=meta.get("visible_to", []),
                    order=meta.get("order", 0),
                    version=meta.get("version", "v1"),
                    metadata=json.dumps(extra_meta, default=str),
                )

                batch.add_object(
                    properties=rag_chunk.model_dump(),
                    uuid=rec["id"],
                    vector=rec.get("embedding"),
                )

    def index(self, doc_id: str, text: str, metadata: Dict[str, Any]):
        """
        Weaviate automatically indexes text for BM25 during upsert.
        """
        return None

    def bulk_index(self, items: List[Dict[str, Any]]):
        """
        Weaviate handles BM25 indexing automatically during upsert.
        """
        return None

    def search(
        self,
        query_or_embedding: str | List[float],
        k: int,
        filters: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        if isinstance(query_or_embedding, (list, tuple)):
            return self.search_vector(query_or_embedding, k, filters)
        return self.search_bm25(query_or_embedding, k, filters)

    def _build_hit_metadata(self, props: Dict[str, Any]) -> Dict[str, Any]:
        extra = _parse_metadata(props.get("metadata"))
        return {
            **extra,
            "doc_id": props.get("doc_id", ""),
            "tenant_id": props.get("tenant_id", "default"),
            "visibility": props.get("visibility", "tenant"),
            "visible_to": props.get("visible_to", []),
            "order": props.get("order", 0),
            "version": props.get("version", "v1"),
        }

    def search_vector(
        self,
        embedding: List[float],
        k: int,
        filters: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        logger.info(f"Weaviate vector searching for k={k}...")
        collection = self.client.collections.get(self.index_name)
        weaviate_filter = self._convert_filters(filters)

        response = collection.query.near_vector(
            near_vector=embedding,
            limit=k,
            filters=weaviate_filter,
            return_metadata=wvc.query.MetadataQuery(distance=True),
        )

        hits = []
        for obj in response.objects:
            props = obj.properties
            dist = obj.metadata.distance if obj.metadata.distance is not None else 1.0
            score = 1.0 - dist

            hits.append(
                {
                    "chunk_id": props.get("chunk_id", str(obj.uuid)),
                    "doc_id": props.get("doc_id", ""),
                    "text": props.get("text", ""),
                    "metadata": self._build_hit_metadata(props),
                    "score": float(score),
                    "source": "weaviate_vector",
                }
            )

        return hits

    def search_bm25(
        self,
        query: str,
        k: int,
        filters: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        logger.info(f"Weaviate BM25 searching for: {query}")
        collection = self.client.collections.get(self.index_name)
        weaviate_filter = self._convert_filters(filters)

        response = collection.query.bm25(
            query=query,
            limit=k,
            filters=weaviate_filter,
            return_metadata=wvc.query.MetadataQuery(score=True),
        )

        hits = []
        for obj in response.objects:
            props = obj.properties
            hits.append(
                {
                    "chunk_id": props.get("chunk_id", str(obj.uuid)),
                    "doc_id": props.get("doc_id", ""),
                    "text": props.get("text", ""),
                    "metadata": self._build_hit_metadata(props),
                    "score": float(obj.metadata.score) if obj.metadata.score else 0.0,
                    "source": "weaviate_bm25",
                }
            )

        return hits

    # -----------------------------
    # RECURSIVE FILTER CONVERSION
    # -----------------------------
    def _convert_filters(self, filters: Dict[str, Any] | None):
        if not filters:
            return None

        def convert(node: Dict[str, Any]):
            clauses = []
            for key, value in node.items():
                if value is None:
                    continue
                if key == "$or":
                    sub = [c for c in (convert(item) for item in value) if c is not None]
                    if len(sub) == 1:
                        clauses.append(sub[0])
                    elif len(sub) > 1:
                        clauses.append(wvc.query.Filter.any_of(sub))
                elif key == "$and":
                    sub = [c for c in (convert(item) for item in value) if c is not None]
                    if len(sub) == 1:
                        clauses.append(sub[0])
                    elif len(sub) > 1:
                        clauses.append(wvc.query.Filter.all_of(sub))
                elif isinstance(value, dict) and "$in" in value:
                    vals = [v for v in value["$in"] if v is not None]
                    if vals:
                        clauses.append(wvc.query.Filter.by_property(key).contains_any(vals))
                elif isinstance(value, list):
                    vals = [v for v in value if v is not None]
                    if vals:
                        clauses.append(wvc.query.Filter.by_property(key).contains_any(vals))
                else:
                    clauses.append(wvc.query.Filter.by_property(key).equal(value))

            if not clauses:
                return None
            if len(clauses) == 1:
                return clauses[0]
            return wvc.query.Filter.all_of(clauses)

        return convert(filters)
