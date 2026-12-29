from .store import PromptStore, InMemoryPromptStore
from typing import Optional, List

class PromptRegistry:
    """
    Central registry for all prompt templates.
    Supports:
      - versioning
      - tenant overrides
      - use-case routing
    """
    def __init__(self, store: Optional[PromptStore] = None, default_version: str = "v1"):
        if store is None:
            store = InMemoryPromptStore()   # Use file-based store by default
        self.store = store
        self.default_version = default_version

    def list_available(self) -> List[str]:
        """
        Returns all available prompt names (e.g., ["rag_core", "context_fusion", ...])
        """
        return self.store.list_available()

    def update(self, key: str, version: str, content: str, tenant_id: Optional[str] = None):
        """
        Update or add a prompt template.
        """
        self.store.set(key, version, content, tenant_id)

    def get_versions(self, name: str) -> List[str]:
        """
        Returns available versions for a prompt (e.g., ["v1", "v2"])
        """
        return self.store.get_versions(name)

    def get(
        self,
        key: str,
        version: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        version = version or self.default_version
        content = self.store.get(key, version, tenant_id)
        if not content:
            raise KeyError(f"Prompt not found: key={key}, version={version}, tenant={tenant_id}")
        return content

    # Convenience wrappers for common RAG prompts
    def rag_core(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("rag_core", version, tenant_id)

    def context_fusion(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("context_fusion", version, tenant_id)

    def query_rewrite(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("query_rewrite", version, tenant_id)

    def self_check(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("self_check", version, tenant_id)

    def self_check_system(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("self_check_system", version, tenant_id)

    def citation_normalize(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("citation_normalize", version, tenant_id)

    def summary_enrich(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("summary_enrich", version, tenant_id)    

    def fall_back(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("fall_back", version, tenant_id)

    def fall_back_system(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("fall_back_system", version, tenant_id)

    def intent_classifier(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("intent_classifier", version, tenant_id)

    def image_extract(self, tenant_id: Optional[str] = None, version: Optional[str] = None) -> str:
        return self.get("image_extract", version, tenant_id)
