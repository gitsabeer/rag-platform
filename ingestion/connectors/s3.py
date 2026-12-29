"""
AWS S3 / S3-compatible object storage connector for document ingestion.
"""

import mimetypes
from pathlib import Path
from typing import Any, Iterable, List, Optional

from ingestion.connectors.filesystem import SUPPORTED_EXTENSIONS
from retrieval.models import RawDocument
from shared.logger_util import get_logger

logger = get_logger(__name__)


class S3Connector:
    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        region_name: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        tenant_id: str = "default",
        visibility: str = "tenant",
        visible_to: Optional[List[str]] = None,
        s3_client: Optional[Any] = None,
    ):
        self.bucket = bucket
        self.prefix = prefix
        self.tenant_id = tenant_id
        self.visibility = visibility
        self.visible_to = list(visible_to or [])

        if s3_client is not None:
            self.client = s3_client
        else:
            try:
                import boto3
            except ImportError as exc:
                raise ImportError(
                    "boto3 is required for S3Connector. Install it with: pip install boto3"
                ) from exc
            self.client = boto3.client(
                "s3",
                region_name=region_name,
                endpoint_url=endpoint_url,
            )

    def _list_objects(self) -> Iterable[dict[str, Any]]:
        if hasattr(self.client, "get_paginator"):
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
                for obj in page.get("Contents", []):
                    yield obj
        else:
            resp = self.client.list_objects_v2(Bucket=self.bucket, Prefix=self.prefix)
            for obj in resp.get("Contents", []):
                yield obj

    def load_documents(self) -> Iterable[RawDocument]:
        """Streams supported files from the S3 bucket/prefix as RawDocument objects."""
        for obj in self._list_objects():
            key = obj.get("Key", "")
            if not key or key.endswith("/"):
                continue

            ext = Path(key).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            try:
                response = self.client.get_object(Bucket=self.bucket, Key=key)
                body = response["Body"].read()
            except Exception as exc:
                logger.error(f"Failed to download s3://{self.bucket}/{key}: {exc}")
                continue

            filename = Path(key).name
            mime_type = response.get("ContentType") or mimetypes.guess_type(filename)[0]
            etag = str(obj.get("ETag", "")).strip('"')
            last_modified = obj.get("LastModified")

            yield RawDocument(
                doc_id=key,
                source="s3",
                uri=f"s3://{self.bucket}/{key}",
                content=body,
                metadata={
                    "bucket": self.bucket,
                    "key": key,
                    "filename": filename,
                    "ext": ext,
                    "mime_type": mime_type or "application/octet-stream",
                    "etag": etag,
                    "size_bytes": len(body),
                    "last_modified": last_modified.isoformat() if hasattr(last_modified, "isoformat") else str(last_modified or ""),
                },
                version=etag or "v1",
                tenant_id=self.tenant_id,
                visibility=self.visibility,
                visible_to=self.visible_to,
            )


def load_from_s3(
    bucket: str,
    prefix: str = "",
    tenant_id: str = "default",
    **kwargs: Any,
) -> Iterable[RawDocument]:
    connector = S3Connector(bucket=bucket, prefix=prefix, tenant_id=tenant_id, **kwargs)
    return connector.load_documents()
