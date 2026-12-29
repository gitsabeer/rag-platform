# `infra` — Infrastructure as Code

> **Status:** Placeholder / Planned

The `infra` module is reserved for Infrastructure as Code (IaC) and local deployment definitions that provision the platform's backing services.

---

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
- **Cache & Persistence:** Redis (embedding/query caching) and metrics/evaluation database storage.
- **Monitoring:** Dashboards, log sinks, and alerting rules wired to `observability/`.
- **Local Development:** Local OpenSearch (+ optional Dashboards) is provided in [`../docker-compose.yml`](../docker-compose.yml) (`docker compose up -d opensearch`). Extend with Weaviate, Ollama, and Redis as needed.
