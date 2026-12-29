# rag_graph/prompts/store.py
"""
Prompt store for loading prompt templates.
Supports per-tenant overrides.
"""
from typing import Dict, Optional, List
from pathlib import Path

class PromptStore:
    """
    Abstract interface for storing and retrieving prompt templates.
    Implementations:
      - InMemoryPromptStore
      - FilePromptStore
      - DBPromptStore (Redis/Postgres/etc.)
    """
    def __init__(self, templates_dir: str = "rag_graph/prompts/templates"):
        self.base_dir = Path(templates_dir)

    def get(self, key: str, version: str, tenant_id: Optional[str] = None) -> Optional[str]:
        raise NotImplementedError

    def set(self, key: str, version: str, content: str, tenant_id: Optional[str] = None):
        raise NotImplementedError    

    def list_available(self) -> List[str]:
        """
        Returns all available prompt names (e.g., ["rag_core", "fusion", ...])
        """
        return [p.stem.split("_")[0] for p in self.base_dir.glob("*.txt")]


    def load(self, name: str, version: str = "v1") -> str:
        """
        Loads a prompt template.
        Supports tenant-specific overrides via [tenant]/{name}_{version}.txt
        """
        # tenant_id comes from the RAG graph state (not available here)
        # For now, load base template
        
        path = self.base_dir / f"{name}_{version}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Prompt template {name} v{version} not found at {path}")
        
        return path.read_text(encoding="utf-8")
    
    def load_for_tenant(
        self,
        name: str,
        tenant_id: str,
        version: str = "v1"
    ) -> str:
        """
        Load tenant-specific prompt template if exists, otherwise load base.
        """
        # Tenant-specific location (not implemented yet)
        tenant_path = self.base_dir / tenant_id / f"{name}_{version}.txt"
        if tenant_path.exists():
            return tenant_path.read_text(encoding="utf-8")
        
        # Fallback to base
        return self.load(name, version)


class InMemoryPromptStore(PromptStore):
    def __init__(self):
        super().__init__()
        # Structure:
        # store[key][version]["default" | tenant_id] = content
        self.store: Dict[str, Dict[str, Dict[str, str]]] = {}

    def list_available(self) -> List[str]:
        return sorted(self.store.keys())

    def get_versions(self, name: str) -> List[str]:
        if name not in self.store:
            return []
        return sorted(self.store[name].keys())

    def get(self, key: str, version: str, tenant_id: Optional[str] = None) -> Optional[str]:
        if key not in self.store:
            return None
        if version not in self.store[key]:
            return None

        # Tenant override
        if tenant_id and tenant_id in self.store[key][version]:
            return self.store[key][version][tenant_id]

        # Default
        return self.store[key][version].get("default")

    def set(self, key: str, version: str, content: str, tenant_id: Optional[str] = None):
        if key not in self.store:
            self.store[key] = {}
        if version not in self.store[key]:
            self.store[key][version] = {}

        bucket = tenant_id or "default"
        self.store[key][version][bucket] = content