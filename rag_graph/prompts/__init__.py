# rag_graph/prompts/__init__.py
from .store import InMemoryPromptStore
from .registry import PromptRegistry

def load_prompts() -> PromptRegistry:
    store = InMemoryPromptStore()

    # Load templates from files
    import pathlib
    base = pathlib.Path(__file__).parent / "templates"

    def load(key: str, filename: str, version: str = "v1"):
        content = (base / filename).read_text().strip()
        store.set(key, version, content)

    load("rag_core", "rag_core_v1.txt")
    load("context_fusion", "context_fusion_v1.txt")
    load("query_rewrite", "query_rewrite_v1.txt")
    load("self_check", "self_check_v1.txt")
    load("self_check_system", "self_check_syste_v1.txt") # Based on your previous file names
    load("citation_normalize", "citation_normalize_v1.txt")
    load("summary_enrich", "summary_enrich_v1.txt")
    load("fall_back", "fall_back_v1.txt")
    load("fall_back_system", "fall_back_system_v1.txt")
    load("intent_classifier", "intent_classifier_v1.txt")
    load("image_extract", "image_extract_v1.txt")

    return PromptRegistry(store)

# Default global registry (pre-loaded)
prompt_registry = load_prompts()

# Convenience re-exports
get = prompt_registry.get
rag_core = prompt_registry.rag_core
context_fusion = prompt_registry.context_fusion
query_rewrite = prompt_registry.query_rewrite
self_check = prompt_registry.self_check
self_check_system = prompt_registry.self_check_system
citation_normalize = prompt_registry.citation_normalize
summary_enrich = prompt_registry.summary_enrich
fall_back = prompt_registry.fall_back
fall_back_system = prompt_registry.fall_back_system
intent_classifier = prompt_registry.intent_classifier
image_extract = prompt_registry.image_extract
update = prompt_registry.update
