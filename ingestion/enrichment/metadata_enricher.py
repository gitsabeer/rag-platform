from retrieval.models import Chunk



def enrich_metadata(chunk: Chunk, extra: dict | None = None) -> Chunk:
    md = dict(chunk.metadata)
    if extra:
        md.update(extra)
    # example: derive doc_type from uri/ext
    ext = (md.get("ext") or "").lower()
    if ext in {".md", ".markdown"}:
        md.setdefault("doc_type", "markdown")
    elif ext == ".pdf":
        md.setdefault("doc_type", "pdf")
    elif ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}:
        md.setdefault("doc_type", "image")
    else:
        md.setdefault("doc_type", "text")

    chunk.metadata = md
    return chunk



