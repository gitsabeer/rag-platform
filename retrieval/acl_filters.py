"""ACLs + tenant isolation for multi-tenant RAG."""

from typing import Iterable, Optional, List, Any

from .models import Chunk, SearchFilter

from typing import Dict, Any, List


def build_acl_filters(
    tenant_id: str,
    user_id: str,
    user_groups: List[str],
) -> Dict[str, Any]:
    """
    Returns a filter object that your vector/BM25 backends understand.
    Conceptual logic:
      - tenant_id must match
      - AND (
          visibility == "public"
          OR (visibility == "tenant")
          OR (visibility == "restricted" AND user in visible_to)
        )
    """
    principals = [user_id, *user_groups]

    return {
        "tenant_id": tenant_id,
        "$or": [
            {"visibility": "public"},
            {"visibility": "tenant"},
            {
                "visibility": "restricted",
                "visible_to": {"$in": principals},
            },
        ],
    }


class ACLFilter:
    """
    Interface for all ACL/multi-tenancy filters.
    Each filter can:
      - modify chunks during ingestion (tenant mapping, access tag enrichment)
      - produce search filters for retrieval
      - be combined into a chain that runs on all tenant traffic
    """

    def filter_ingest(self, chunks: Iterable[Chunk]) -> Iterable[Chunk]:
        """
        Apply tenant mapping / access tagging to chunks before indexing.
        """
        raise NotImplementedError

    def to_search_filters(self, user_id: Optional[str] = None, groups: Optional[List[str]] = None) -> SearchFilter:
        """
        Convert user/group info into retrieval filters.
        Can return a structured filter object.
        """
        raise NotImplementedError
  
