# `infra` — Infrastructure as Code & Containerization

The `infra` directory houses Infrastructure as Code (IaC) scaffolding (`terraform/`), complemented by the root containerization and local stack files.

---

## Existing Deployment Files

- [`../Dockerfile`](../Dockerfile) — Non-root Python 3.12 production container image (with OpenShift `restricted-v2` group-`0` writable `/app/logs` and HuggingFace cache dir) and `/health` `HEALTHCHECK`.
- [`../docker-compose.yml`](../docker-compose.yml) — Full-stack local orchestration (`docker compose up -d --build`) running FastAPI (`api` on `:8000` with persistent `hf-cache`), OpenSearch (`:9200`), self-hosted Valkey/Redis (`:6379`), PostgreSQL (`:5432`), optional OpenSearch Dashboards (`--profile dashboards`), and optional self-hosted **Prometheus (`:9090`) + Grafana OSS (`:3000`)** (`--profile monitoring`).

## Directory Structure

```text
infra/
├── monitoring/
│   ├── prometheus.yml                                           # Scrapes /metrics on api:8000 & host.docker.internal:8000
│   └── grafana/
│       ├── provisioning/datasources/prometheus.yml              # Auto-provisions Prometheus datasource
│       ├── provisioning/dashboards/dashboards.yml               # Auto-loads dashboard JSONs
│       └── dashboards/rag_platform_overview.json                # Prebuilt RAG Platform observability dashboard
└── terraform/                                                   # Planned Terraform modules (currently empty)
```

---

## Planned Scope

- **Vector & BM25 Search:** Managed OpenSearch or Weaviate cluster provisioning, index policies, and networking.
- **Object Storage:** S3 / Blob storage buckets for raw and parsed documents.
- **Message Bus:** Kafka / Azure Service Bus / PubSub topics for incremental ingestion (`ingestion/jobs/watch_changes.py`).
- **Cache & Persistence:** Redis (embedding/query caching) and managed SQL/warehouse metrics storage.
- **Monitoring:** Dashboards, log sinks, and alerting rules wired to `observability/`.
