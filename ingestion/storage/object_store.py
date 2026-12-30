"""
Raw & parsed document archival storage (`LocalObjectStore`, `S3ObjectStore` for AWS S3 / MinIO,
and `NullObjectStore`).

Enables:
  - Durable retention of original uploaded/ingested binaries (`raw`) alongside extracted
    Markdown/text (`parsed`) for auditing, re-chunking without re-fetching, and HTTP download.
  - Zero-cost local filesystem archival by default, with drop-in switch to AWS S3 or
    self-hosted MinIO via `OBJECT_STORE_BACKEND=s3`.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, Protocol, Tuple

from config.settings import global_config
from shared.logger_util import get_logger

logger = get_logger(__name__)

_SAFE_PART_RE = re.compile(r"[^a-zA-Z0-9._\-]+")


def _safe_rel_path(doc_id: str) -> str:
    parts = [
        _SAFE_PART_RE.sub("_", seg).strip("._-")
        for seg in (doc_id or "document").replace("\\", "/").split("/")
        if seg and seg not in {".", ".."}
    ]
    cleaned = [p for p in parts if p]
    return "/".join(cleaned) if cleaned else "document"


def _safe_tenant(tenant_id: str) -> str:
    cleaned = _SAFE_PART_RE.sub("_", (tenant_id or "default").strip()).strip("._-")
    return cleaned or "default"


class ObjectStore(Protocol):
    backend_name: str

    def put_raw(
        self,
        tenant_id: str,
        doc_id: str,
        content: bytes,
        content_type: str = "application/octet-stream",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Stores original raw bytes and returns the archive URI."""
        ...

    def put_parsed(
        self,
        tenant_id: str,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Stores parsed text/Markdown and returns the archive URI."""
        ...

    def get_raw(self, tenant_id: str, doc_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        """Retrieves original raw bytes and stored metadata, or None if not archived."""
        ...

    def get_parsed(self, tenant_id: str, doc_id: str) -> Optional[str]:
        """Retrieves parsed text, or None if not archived."""
        ...

    def delete_doc(self, tenant_id: str, doc_id: str) -> bool:
        """Removes archived raw & parsed artifacts for (tenant_id, doc_id)."""
        ...


class NullObjectStore:
    """No-op archival store when OBJECT_STORE_BACKEND=none."""

    backend_name = "none"

    def put_raw(self, tenant_id: str, doc_id: str, content: bytes, content_type: str = "application/octet-stream", metadata: Optional[Dict[str, Any]] = None) -> str:
        return ""

    def put_parsed(self, tenant_id: str, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        return ""

    def get_raw(self, tenant_id: str, doc_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        return None

    def get_parsed(self, tenant_id: str, doc_id: str) -> Optional[str]:
        return None

    def delete_doc(self, tenant_id: str, doc_id: str) -> bool:
        return False


class LocalObjectStore:
    """
    Filesystem-backed object archive organized as:
      <base_dir>/<tenant_id>/raw/<doc_id>
      <base_dir>/<tenant_id>/raw/<doc_id>.meta.json
      <base_dir>/<tenant_id>/parsed/<doc_id>.md
    """

    backend_name = "local"

    def __init__(self, base_dir: str | Path = "logs/object_store"):
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _raw_paths(self, tenant_id: str, doc_id: str) -> tuple[Path, Path]:
        rel = _safe_rel_path(doc_id)
        raw_path = (self.base_dir / _safe_tenant(tenant_id) / "raw" / rel).resolve()
        if not str(raw_path).startswith(str(self.base_dir)):
            raise ValueError("Invalid archive path traversal detected.")
        meta_path = raw_path.parent / f"{raw_path.name}.meta.json"
        return raw_path, meta_path

    def _parsed_path(self, tenant_id: str, doc_id: str) -> Path:
        rel = _safe_rel_path(doc_id)
        parsed_path = (self.base_dir / _safe_tenant(tenant_id) / "parsed" / f"{rel}.md").resolve()
        if not str(parsed_path).startswith(str(self.base_dir)):
            raise ValueError("Invalid archive path traversal detected.")
        return parsed_path

    def put_raw(
        self,
        tenant_id: str,
        doc_id: str,
        content: bytes,
        content_type: str = "application/octet-stream",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        raw_path, meta_path = self._raw_paths(tenant_id, doc_id)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(content)

        stored_meta = {
            **(metadata or {}),
            "content_type": content_type,
            "doc_id": doc_id,
            "tenant_id": tenant_id,
            "size_bytes": len(content),
        }
        meta_path.write_text(json.dumps(stored_meta, default=str), encoding="utf-8")
        return f"file://{raw_path.as_posix()}"

    def put_parsed(
        self,
        tenant_id: str,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        parsed_path = self._parsed_path(tenant_id, doc_id)
        parsed_path.parent.mkdir(parents=True, exist_ok=True)
        parsed_path.write_text(text or "", encoding="utf-8")
        return f"file://{parsed_path.as_posix()}"

    def get_raw(self, tenant_id: str, doc_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        raw_path, meta_path = self._raw_paths(tenant_id, doc_id)
        if not raw_path.is_file():
            return None
        data = raw_path.read_bytes()
        meta: Dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        return data, meta

    def get_parsed(self, tenant_id: str, doc_id: str) -> Optional[str]:
        parsed_path = self._parsed_path(tenant_id, doc_id)
        if not parsed_path.is_file():
            return None
        return parsed_path.read_text(encoding="utf-8")

    def delete_doc(self, tenant_id: str, doc_id: str) -> bool:
        deleted = False
        raw_path, meta_path = self._raw_paths(tenant_id, doc_id)
        parsed_path = self._parsed_path(tenant_id, doc_id)
        for p in (raw_path, meta_path, parsed_path):
            if p.is_file():
                p.unlink()
                deleted = True
        return deleted


class S3ObjectStore:
    """
    AWS S3 / MinIO / S3-compatible object archive storing:
      s3://<bucket>/<prefix>/<tenant_id>/raw/<doc_id>
      s3://<bucket>/<prefix>/<tenant_id>/parsed/<doc_id>.md
    """

    backend_name = "s3"

    def __init__(
        self,
        bucket: str,
        prefix: str = "rag-archive",
        region_name: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        s3_client: Optional[Any] = None,
    ):
        if not bucket:
            raise ValueError("S3ObjectStore requires a non-empty bucket name.")
        self.bucket = bucket
        self.prefix = (prefix or "").strip("/")

        if s3_client is not None:
            self.client = s3_client
        else:
            import boto3

            self.client = boto3.client(
                "s3",
                region_name=region_name or None,
                endpoint_url=endpoint_url or None,
            )

    def _key(self, tenant_id: str, kind: str, doc_id: str, suffix: str = "") -> str:
        rel = _safe_rel_path(doc_id)
        parts = [p for p in (self.prefix, _safe_tenant(tenant_id), kind, f"{rel}{suffix}") if p]
        return "/".join(parts)

    def put_raw(
        self,
        tenant_id: str,
        doc_id: str,
        content: bytes,
        content_type: str = "application/octet-stream",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        key = self._key(tenant_id, "raw", doc_id)
        s3_meta = {
            str(k).lower(): str(v)[:256]
            for k, v in (metadata or {}).items()
            if v is not None
        }
        s3_meta["doc_id"] = doc_id
        s3_meta["tenant_id"] = tenant_id
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=content,
            ContentType=content_type,
            Metadata=s3_meta,
        )
        return f"s3://{self.bucket}/{key}"

    def put_parsed(
        self,
        tenant_id: str,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        key = self._key(tenant_id, "parsed", doc_id, suffix=".md")
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=(text or "").encode("utf-8"),
            ContentType="text/markdown; charset=utf-8",
            Metadata={"doc_id": doc_id, "tenant_id": tenant_id},
        )
        return f"s3://{self.bucket}/{key}"

    def get_raw(self, tenant_id: str, doc_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        key = self._key(tenant_id, "raw", doc_id)
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=key)
            body = resp["Body"].read()
            meta = dict(resp.get("Metadata") or {})
            if resp.get("ContentType"):
                meta.setdefault("content_type", resp["ContentType"])
            return body, meta
        except Exception:
            return None

    def get_parsed(self, tenant_id: str, doc_id: str) -> Optional[str]:
        key = self._key(tenant_id, "parsed", doc_id, suffix=".md")
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=key)
            return resp["Body"].read().decode("utf-8", errors="ignore")
        except Exception:
            return None

    def delete_doc(self, tenant_id: str, doc_id: str) -> bool:
        deleted = False
        for key in (
            self._key(tenant_id, "raw", doc_id),
            self._key(tenant_id, "parsed", doc_id, suffix=".md"),
        ):
            try:
                self.client.delete_object(Bucket=self.bucket, Key=key)
                deleted = True
            except Exception:
                pass
        return deleted


def build_object_store(
    backend: Optional[str] = None,
    local_dir: Optional[str] = None,
    bucket: Optional[str] = None,
    prefix: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    region_name: Optional[str] = None,
) -> ObjectStore:
    selected = (backend or global_config.object_store_backend or "local").lower().strip()
    if selected == "none":
        return NullObjectStore()

    if selected == "s3":
        resolved_bucket = bucket or global_config.object_store_bucket
        try:
            store = S3ObjectStore(
                bucket=resolved_bucket,
                prefix=prefix if prefix is not None else global_config.object_store_prefix,
                region_name=region_name or global_config.object_store_region or None,
                endpoint_url=endpoint_url or global_config.object_store_endpoint_url or None,
            )
            logger.info(f"Initialized S3ObjectStore archival -> s3://{store.bucket}/{store.prefix}")
            return store
        except Exception as exc:
            logger.warning(
                f"S3ObjectStore unavailable ({exc}); falling back to LocalObjectStore."
            )

    return LocalObjectStore(base_dir=local_dir or global_config.object_store_local_dir)
