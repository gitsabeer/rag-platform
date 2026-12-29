from pathlib import Path
from typing import Iterable, List
import mimetypes
import hashlib
from retrieval.models import RawDocument

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".md",
    ".markdown",
    ".txt",
    ".html",
    ".htm",
    ".docx",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
    ".tiff",
    ".tif",
}

def load_from_directory(
    root: str,
    source: str = "filesystem",
    tenant_id: str = "default",
) -> Iterable[RawDocument]:
    root_path = Path(root)
    for path in root_path.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        content = path.read_bytes()
        rel = path.relative_to(root_path)
        subject = rel.parts[0] if len(rel.parts) > 1 else "general"
        mime_type, _ = mimetypes.guess_type(str(path))
        yield RawDocument(
            doc_id=rel.as_posix(),
            source=source,
            uri=str(path),
            content=content,
            metadata={
                "ext": ext,
                "filename": path.name,
                "subject": subject,
                "mime_type": mime_type or "application/octet-stream",
            },
            version="v1",
            tenant_id=tenant_id,
        )

class FilesystemConnector:
    def __init__(self, root: str | Path, tenant_id: str = "default"):
        self.root = Path(root)
        self.tenant_id = tenant_id
        if not self.root.exists():
            self.root.mkdir(parents=True, exist_ok=True)

    def scan_directory(self) -> List[RawDocument]:
        """Recursively scan directory and return raw documents."""
        docs = []
        for filepath in self.root.rglob("*"):
            if filepath.is_file():
                docs.append(self._create_raw_document(filepath))
        return docs

    def _create_raw_document(self, filepath: Path) -> RawDocument:
        """Create a RawDocument from a file path."""
        with open(filepath, "rb") as f:
            content_bytes = f.read()

        content_hash = hashlib.sha256(content_bytes).hexdigest()
        uri = str(filepath.absolute())
        content_type, _ = mimetypes.guess_type(uri)

        rel = filepath.relative_to(self.root)
        subject = rel.parts[0] if len(rel.parts) > 1 else "general"

        return RawDocument(
            doc_id=content_hash,
            source="filesystem",
            uri=uri,
            content=content_bytes,
            metadata={
                "filename": filepath.name,
                "ext": filepath.suffix.lower(),
                "extension": filepath.suffix,
                "subject": subject,
                "mime_type": content_type or "application/octet-stream",
                "path": str(filepath.parent),
            },
            tenant_id=self.tenant_id,
        )