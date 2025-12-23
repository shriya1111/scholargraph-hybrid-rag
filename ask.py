import os
import argparse
from pathlib import Path
from typing import Tuple

from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from neo4j import GraphDatabase, Driver

from vector_utils import load_chunks, print_vector_results
from kg_utils import (
    load_entity_config,
    detect_graph_intent,
    kg_neighbors_for_paper,
    kg_papers_by_entities,
    print_graph_context_for_paper,
    print_entity_based_papers,
)


ENV_CANDIDATES = [Path(".env"), Path("env")]
NEO4J_DEFAULT_URI = "bolt://localhost:7687"
NEO4J_DEFAULT_USER = "neo4j"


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
    """Initialise Pinecone client using the new-style SDK."""
    return Pinecone(api_key=api_key)


def get_neo4j_env() -> Tuple[str, str, str]:
    """Read Neo4j connection settings from env (after loading file)."""
    load_env_from_file()
    uri = os.getenv("NEO4J_URI", NEO4J_DEFAULT_URI)
    user = os.getenv("NEO4J_USER", NEO4J_DEFAULT_USER)
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise SystemExit(
            "NEO4J_PASSWORD is required for graph mode.\n"
            "Set NEO4J_PASSWORD in your env or .env / env file before running graph-powered queries."
        )
    return uri, user, password


def get_neo4j_driver() -> Driver:
    uri, user, password = get_neo4j_env()
    return GraphDatabase.driver(uri, auth=(user, password))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions against ScholarGraph-MVP.")
    parser.add_argument("question", type=str, help="Your question, in quotes.")
    parser.add_argument("--top_k", type=int, default=6, help="Number of results to retrieve.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "vector"],
        default="auto",
        help="Retrieval mode: 'vector' only or 'auto' (vector + optional KG context).",
    )
    args = parser.parse_args()

    api_key, index_name, namespace, env = get_env()
    pc = init_pinecone_client(api_key)

    # Load local chunk cache so we can display snippets.
    id_to_chunk = load_chunks()

    # Load embedding model
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    query_vec = model.encode(args.question)

    index = pc.Index(index_name)

    result = index.query(
        vector=query_vec.tolist(),
        top_k=args.top_k,
        include_metadata=True,
        namespace=namespace,
    )

    matches = result.get("matches") or []

    # Always print vector-based evidence first.
    top_papers = print_vector_results(args.question, matches, id_to_chunk)

    if args.mode == "vector":
        return

    # Auto mode: optionally augment with KG context.
    entities_cfg = load_entity_config()
    use_graph, matched_entities = detect_graph_intent(args.question, entities_cfg)

    if not use_graph:
        return

    # If we decide to use the KG, open a Neo4j driver and show context around the top paper
    # plus any entity-based paper matches.
    if not top_papers:
        return

    driver = get_neo4j_driver()
    try:
        primary_paper = top_papers[0]
        neighbors = kg_neighbors_for_paper(driver, primary_paper)
        print_graph_context_for_paper(primary_paper, neighbors)

        if matched_entities:
            entity_results = kg_papers_by_entities(driver, matched_entities)
            print_entity_based_papers(entity_results)
    finally:
        driver.close()


if __name__ == "__main__":
    main()


