# `infra` — Infrastructure as Code & Containerization

The `infra` directory houses Infrastructure as Code (IaC) scaffolding (`terraform/`), complemented by the root containerization and local stack files.

---

## Existing Deployment Files

- [`../Dockerfile`](../Dockerfile) — Non-root Python 3.12 production container image for the FastAPI RAG service with `/health` `HEALTHCHECK`.
- [`../docker-compose.yml`](../docker-compose.yml) — Local single-node OpenSearch (`2.19.1`), self-hosted Valkey/Redis (`valkey/valkey:8-alpine` on port `6379` with `256mb` LRU eviction), PostgreSQL (`postgres:16-alpine` on port `5432` for `PostgresMetricsStore`), and optional OpenSearch Dashboards (`docker compose --profile dashboards up -d`).

## Directory Structure

```text
infra/
└── terraform/   # Planned Terraform modules (currently empty)
```

---

## Planned Scope

- **Vector & BM25 Search:** Managed OpenSearch or Weaviate cluster provisioning, index policies, and networking.
- **Object Storage:** S3 / Blob storage buckets for raw and parsed documents.
- **Message Bus:** Kafka / Azure Service Bus / PubSub topics for incremental ingestion (`ingestion/jobs/watch_changes.py`).
- **Cache & Persistence:** Redis (embedding/query caching) and managed SQL/warehouse metrics storage.
- **Monitoring:** Dashboards, log sinks, and alerting rules wired to `observability/`.
