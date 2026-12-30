from pydantic import ConfigDict
from pydantic_settings import BaseSettings

class GlobalConfig(BaseSettings):
    default_top_k: int = 5
    default_tenant_id: str = "default"
    default_user_groups: list[str] = []
    
    vector_db_provider: str = "opensearch"
    bm25_db_provider: str = "opensearch"
    index_name: str = "RAGChunk"
    
    weaviate_url: str = "http://localhost:8080"
    weaviate_api_key: str | None = None
    weaviate_host: str = "localhost"
    weaviate_port: int = 8080
    weaviate_grpc_port: int = 50051

    opensearch_url: str = "http://localhost:9200"
    opensearch_user: str = "admin"
    opensearch_password: str = "admin"
    opensearch_verify_certs: bool = True
    opensearch_knn_engine: str = "lucene"      # options: "lucene", "faiss", "nmslib"
    opensearch_knn_space_type: str = "cosinesimil"
    
    # Embedding Configuration
    embedding_mode: str = "local"  # options: "local", "cloud"
    local_embedding_library: str = "sentence-transformers" # options: "sentence-transformers", "fastembed"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int | None = None
    reranker_model: str = "bge-reranker-base"
    min_rerank_score: float = 0.05  # Drop low-signal reranked chunks below this probability (0.0 disables)
    dedupe_similarity_threshold: float = 0.90  # Near-duplicate chunk suppression threshold (1.0 exact only)
    enable_confidence_gate: bool = True  # Short-circuit / fallback when retrieval confidence is below threshold
    min_retrieval_confidence: float = 0.15  # Minimum retrieval confidence required before LLM generation
    enable_agentic_orchestrator: bool = True  # Enable dynamic search strategy selection & multi-step reasoning
    agent_max_steps: int = 3  # Maximum sub-query hops in multi-step agentic retrieval

    # Embedding Cache (Self-hosted Redis/Valkey or in-memory LRU+TTL)
    embedding_cache_backend: str = "redis"  # options: "redis", "memory", "none"
    redis_url: str = "redis://localhost:6379/0"
    embedding_cache_ttl_seconds: int = 3600
    embedding_cache_max_entries: int = 2048

    # Multi-Turn Conversation Memory (reuses self-hosted Redis/Valkey with in-memory fallback)
    conversation_memory_backend: str = "redis"  # options: "redis", "memory", "none"
    conversation_ttl_seconds: int = 3600
    conversation_max_turns: int = 10
    
    # LLM Configuration
    default_chat_provider: str = "gemini"
    default_embedding_provider: str = "local"
    vision_provider: str | None = None  # defaults to default_chat_provider when None
    max_retries: int = 2
    
    # API Keys & Model Names
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o"
    openai_vision_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"
    
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_vision_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    
    local_chat_model: str = "llama3.1:latest"
    local_vision_model: str = "llama3.2-vision"
    max_image_size_mb: int = 20
    max_upload_size_mb: int = 25

    # Async Event-Driven Ingestion Queue (reuses Redis/Valkey Streams with in-memory fallback)
    ingestion_queue_backend: str = "redis"  # options: "redis", "memory"
    ingestion_stream_key: str = "rag:ingest:events"
    ingestion_dlq_stream_key: str = "rag:ingest:dlq"
    ingestion_consumer_group: str = "rag-ingest-workers"
    upload_staging_dir: str = "logs/uploads"

    # Raw + Parsed Document Object Storage Archival (local filesystem or AWS S3 / MinIO)
    object_store_backend: str = "local"  # options: "local", "s3", "none"
    object_store_local_dir: str = "logs/object_store"
    object_store_bucket: str = ""
    object_store_prefix: str = "rag-archive"
    object_store_endpoint_url: str = ""  # Optional MinIO / S3-compatible endpoint URL
    object_store_region: str = ""

    # Security & Guardrails
    auth_mode: str = "none"  # options: "none", "api_key", "jwt"
    require_auth: bool = False  # legacy shorthand: when True and auth_mode=="none", behaves as "api_key"
    api_key: str = ""

    # JWT / OIDC Verification (used when auth_mode == "jwt")
    jwt_jwks_url: str = ""
    jwt_public_key: str = ""
    jwt_secret_key: str = ""
    jwt_algorithms: list[str] = ["RS256", "ES256"]
    jwt_issuer: str = ""
    jwt_audience: str = ""
    jwt_jwks_cache_ttl_seconds: int = 300
    jwt_leeway_seconds: int = 10
    jwt_user_claim: str = "sub"
    jwt_tenant_claim: str = "tenant_id"
    jwt_groups_claim: str = "groups"
    jwt_require_tenant_claim: bool = True

    enable_guardrails: bool = True
    enable_pii_redaction: bool = True
    max_query_length: int = 4000

    # Per-Tenant Rate Limiting (reuses self-hosted Redis/Valkey with in-memory fallback)
    rate_limit_enabled: bool = True
    rate_limit_backend: str = "redis"  # options: "redis", "memory", "none"
    rate_limit_requests_per_minute: int = 60
    rate_limit_window_seconds: int = 60

    # CORS Middleware
    cors_allowed_origins: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8000",
    ]
    cors_allow_credentials: bool = True
    cors_allowed_methods: list[str] = ["GET", "POST", "OPTIONS"]
    cors_allowed_headers: list[str] = ["*"]

    # Metrics & Observability
    metrics_store_backend: str = "sqlite"  # options: "sqlite", "postgres", "logger"
    metrics_db_path: str = "logs/metrics.db"
    database_url: str = ""  # e.g. postgresql://rag:rag@localhost:5432/rag_metrics
    postgres_pool_min_size: int = 1
    postgres_pool_max_size: int = 10
    enable_prometheus_metrics: bool = True
    otel_enabled: bool = False
    otel_service_name: str = "rag-platform"
    otel_exporter_otlp_endpoint: str = ""  # e.g. http://localhost:4318/v1/traces
    # local_embedding_model is already defined above

    @property
    def resolved_embedding_dimension(self) -> int:
        if self.embedding_dimension is not None:
            return self.embedding_dimension

        known_dimensions = {
            "BAAI/bge-small-en-v1.5": 384,
            "sentence-transformers/all-MiniLM-L6-v2": 384,
            "all-MiniLM-L6-v2": 384,
            "BAAI/bge-base-en-v1.5": 768,
            "nomic-embed-text": 768,
            "text-embedding-004": 768,
            "BAAI/bge-large-en-v1.5": 1024,
            "text-embedding-3-small": 1536,
            "text-embedding-ada-002": 1536,
            "text-embedding-3-large": 3072,
        }
        if self.embedding_mode == "local":
            return known_dimensions.get(self.local_embedding_model, 384)
        if self.default_embedding_provider == "openai":
            return known_dimensions.get(self.openai_embedding_model, 1536)
        if self.default_embedding_provider == "gemini":
            return 768
        return 768
    
    model_config = ConfigDict(env_file=".env", extra="ignore")

global_config = GlobalConfig()
