import json
from pathlib import Path
from typing import Dict, Any, List


DATA_DIR = Path("./data")
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"


def load_chunks() -> Dict[str, Dict[str, Any]]:
    """Load chunks from the local JSONL cache into a dict keyed by id."""
    if not CHUNKS_PATH.exists():
        raise SystemExit(
            "Local cache ./data/chunks.jsonl not found.\n"
            "Run `python ingest_and_index.py` first to ingest and index your PDFs."
        )

    id_to_chunk: Dict[str, Dict[str, Any]] = {}
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            id_to_chunk[record["id"]] = record
    return id_to_chunk


def format_snippet(text: str, max_chars: int = 350) -> str:
    text = text.replace("\n", " ").replace("\r", " ")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def print_vector_results(
    question: str,
    matches: List[Dict[str, Any]],
    id_to_chunk: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Print vector search results and return list of top paper ids (filenames)."""
    if not matches:
        print("No results found in Pinecone index.")
        return []

    print(f"Query: {question}")
    print(f"Top {len(matches)} result(s):\n")

    sources = []
    top_papers: List[str] = []

    for rank, match in enumerate(matches, start=1):
        mid = match["id"]
        score = match.get("score", 0.0)
        metadata = match.get("metadata", {}) or {}

        paper = metadata.get("paper", "unknown")
        chunk_id = metadata.get("chunk_id", "unknown")
        page_start = metadata.get("page_start", "?")
        page_end = metadata.get("page_end", "?")

        if paper not in top_papers:
            top_papers.append(paper)

        chunk = id_to_chunk.get(mid, {})
        text = chunk.get("text", "")

        print(f"Rank {rank}, score={score:.4f}")
        print(f"[{paper} | chunk {chunk_id} | pages {page_start}-{page_end}]")
        print(format_snippet(text))
        print("----")

        sources.append((paper, chunk_id))

    print("Sources:")
    for paper, chunk_id in sources:
        print(f"({paper}, {chunk_id})")

    return top_papers


