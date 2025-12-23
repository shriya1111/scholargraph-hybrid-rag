import os
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

import fitz  # PyMuPDF
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec


PAPERS_DIR = Path("./papers")
DATA_DIR = Path("./data")
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
ENV_CANDIDATES = [Path(".env"), Path("env")]


def load_env_from_file() -> None:
    """Load simple KEY=VALUE lines from a local env file into os.environ.

    Supports either `.env` or `env` in the project root. Existing environment
    variables are not overwritten.
    """
    for path in ENV_CANDIDATES:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
        except OSError:
            # If we can't read the file, just skip it.
            pass
        # Only load the first env-style file we find.
        break


def get_env() -> Tuple[str, str, str, str]:
    """Load env file (if present) and read required Pinecone-related variables."""
    # First, try to populate os.environ from a local env file.
    load_env_from_file()
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX", "scholargraph-mvp")
    host = os.getenv("PINECONE_HOST")
    env = os.getenv("PINECONE_ENV")
    namespace = os.getenv("PINECONE_NAMESPACE", "default")

    if not api_key:
        raise SystemExit(
            "PINECONE_API_KEY is required.\n"
            "Sign up for a free Pinecone Starter key and export PINECONE_API_KEY before running."
        )

    if not (host or env):
        raise SystemExit(
            "You must set either PINECONE_ENV (e.g. 'gcp-starter') for the classic Pinecone client\n"
            "or PINECONE_HOST if you are using the newer serverless client.\n"
            "Example:\n"
            "  export PINECONE_ENV=gcp-starter\n"
        )

    return api_key, index_name, namespace, env


def init_pinecone_client(api_key: str) -> Pinecone:
    """Initialise the Pinecone client (new-style SDK)."""
    return Pinecone(api_key=api_key)


def load_pdfs(max_pdfs: int = 10) -> List[Path]:
    """Return list of PDF paths from ./papers, enforcing the <=10 constraint."""
    if not PAPERS_DIR.exists():
        raise SystemExit("Expected a ./papers directory with up to 10 PDFs.")

    pdfs = sorted([p for p in PAPERS_DIR.iterdir() if p.suffix.lower() == ".pdf"])
    if len(pdfs) == 0:
        raise SystemExit("No PDFs found in ./papers. Add up to 10 PDFs and re-run.")
    if len(pdfs) > max_pdfs:
        raise SystemExit(
            f"Found {len(pdfs)} PDFs in ./papers. This MVP only supports up to 10."
        )
    return pdfs


def extract_pages(pdf_path: Path) -> List[str]:
    """Extract text per page from a PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    pages = []
    try:
        for page in doc:
            pages.append(page.get_text())
    finally:
        doc.close()
    return pages


def chunk_paragraphs(
    pages: List[str],
    target_chars: int = 1500,
    min_chars: int = 1200,
    max_chars: int = 1800,
) -> List[Dict[str, Any]]:
    """
    Chunk text by paragraphs across pages into ~1200–1800 character chunks.

    Returns a list of dicts with:
      - text
      - page_start
      - page_end
    """
    chunks: List[Dict[str, Any]] = []
    buffer: List[str] = []
    buffer_len = 0
    chunk_page_start = 1

    def flush_buffer(end_page: int) -> None:
        nonlocal buffer, buffer_len, chunk_page_start
        if not buffer:
            return
        text = "\n\n".join(buffer).strip()
        if not text:
            buffer = []
            buffer_len = 0
            return
        chunks.append(
            {
                "text": text,
                "page_start": chunk_page_start,
                "page_end": end_page,
            }
        )
        buffer = []
        buffer_len = 0
        chunk_page_start = end_page + 1

    for page_idx, page_text in enumerate(pages):
        page_num = page_idx + 1
        paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
        if not paragraphs:
            continue
        for para in paragraphs:
            para_len = len(para)
            # If adding this paragraph would overshoot the hard max, flush first.
            if buffer and buffer_len + para_len > max_chars:
                flush_buffer(page_num if page_num > chunk_page_start else chunk_page_start)
            buffer.append(para)
            buffer_len += para_len + 2  # account for separator
            # If we've reached at least the soft minimum, we can flush.
            if buffer_len >= min_chars and buffer_len >= target_chars:
                flush_buffer(page_num)

    # Flush any remaining text
    if buffer:
        flush_buffer(len(pages))

    return chunks


def ensure_index(pc: Pinecone, index_name: str, dim: int):
    """Create the Pinecone index if needed and return an Index handle.

    Uses a simple serverless spec by default. If the index already exists,
    this is a no-op.
    """
    indexes = pc.list_indexes()

    # Try to extract names in a way that is tolerant to SDK changes.
    names: List[str] = []
    try:
        # Newer clients may expose a .names() helper
        names = list(indexes.names())  # type: ignore[attr-defined]
    except Exception:
        # Fallback: indexes is iterable of dicts or objects with .name
        for item in indexes:
            name = getattr(item, "name", None)
            if not name and isinstance(item, dict):
                name = item.get("name")
            if name:
                names.append(name)

    if index_name not in names:
        # Minimal serverless spec; adjust in Pinecone console if needed.
        pc.create_index(
            name=index_name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    return pc.Index(index_name)


def main() -> None:
    api_key, index_name, namespace, env = get_env()
    pc = init_pinecone_client(api_key)

    print(f"Using Pinecone index '{index_name}' (namespace '{namespace}')")

    pdf_paths = load_pdfs()

    print(f"Found {len(pdf_paths)} PDF(s) in ./papers")

    # Load embedding model once
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embedding_dim = model.get_sentence_embedding_dimension()

    index = ensure_index(pc, index_name, embedding_dim)

    all_chunks: List[Dict[str, Any]] = []
    total_chunks = 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CHUNKS_PATH.exists():
        CHUNKS_PATH.unlink()

    with CHUNKS_PATH.open("w", encoding="utf-8") as f_out:
        for pdf_idx, pdf_path in enumerate(tqdm(pdf_paths, desc="Processing PDFs")):
            filename = pdf_path.name
            file_stem = pdf_path.stem

            pages = extract_pages(pdf_path)
            page_chunks = chunk_paragraphs(pages)

            vectors = []
            for local_chunk_id, chunk in enumerate(page_chunks):
                global_chunk_id = total_chunks + local_chunk_id
                chunk_id_str = f"{file_stem}:{global_chunk_id}"

                metadata = {
                    "paper": filename,
                    "chunk_id": int(global_chunk_id),
                    "page_start": int(chunk["page_start"]),
                    "page_end": int(chunk["page_end"]),
                }

                text = chunk["text"]

                # Embed
                embedding = model.encode(text)
                if isinstance(embedding, np.ndarray):
                    embedding = embedding.tolist()

                vectors.append((chunk_id_str, embedding, metadata))

                record = {
                    "id": chunk_id_str,
                    "text": text,
                    "metadata": metadata,
                }
                f_out.write(json.dumps(record) + "\n")
                all_chunks.append(record)

            total_chunks += len(page_chunks)

            if vectors:
                index.upsert(vectors=vectors, namespace=namespace)

    print(f"\nIngestion complete.")
    print(f"  Num papers : {len(pdf_paths)}")
    print(f"  Num chunks : {total_chunks}")
    print(f"  Pinecone index name : {index_name}")


if __name__ == "__main__":
    main()


