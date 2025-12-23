import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List, Set

import yaml
from neo4j import GraphDatabase, Driver


DATA_DIR = Path("./data")
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
ENTITIES_CONFIG_PATH = Path("./config/entities.yml")
ENV_CANDIDATES = [Path(".env"), Path("env")]


def load_env_from_file() -> None:
    """Load simple KEY=VALUE lines from a local env file into os.environ."""
    for path in ENV_CANDIDATES:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
        except OSError:
            pass
        # Only load the first env-style file we find.
        break


def get_neo4j_env() -> Tuple[str, str, str]:
    """Read Neo4j connection settings from env (after loading file)."""
    load_env_from_file()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise SystemExit(
            "NEO4J_PASSWORD is required.\n"
            "Set NEO4J_PASSWORD in your env or .env / env file before running build_kg.py."
        )
    return uri, user, password


def get_driver() -> Driver:
    uri, user, password = get_neo4j_env()
    return GraphDatabase.driver(uri, auth=(user, password))


def ensure_constraints(driver: Driver) -> None:
    """Create unique constraints for Paper.id and (Entity.name, Entity.type)."""
    cypher_statements = [
        """
        CREATE CONSTRAINT paper_id_unique IF NOT EXISTS
        FOR (p:Paper)
        REQUIRE p.id IS UNIQUE
        """,
        """
        CREATE CONSTRAINT entity_name_type_unique IF NOT EXISTS
        FOR (e:Entity)
        REQUIRE (e.name, e.type) IS UNIQUE
        """,
    ]
    with driver.session() as session:
        for stmt in cypher_statements:
            session.run(stmt)


def load_chunks() -> List[Dict[str, Any]]:
    if not CHUNKS_PATH.exists():
        raise SystemExit(
            "Expected ./data/chunks.jsonl. Run `python ingest_and_index.py` first."
        )
    chunks: List[Dict[str, Any]] = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            chunks.append(json.loads(line))
    return chunks


def collect_papers_and_texts(
    chunks: List[Dict[str, Any]],
    text_char_limit: int = 10_000,
) -> Tuple[Set[str], Dict[str, str], Dict[str, List[str]]]:
    """Return (paper_ids, paper_text_snippets, paper_chunk_texts)."""
    paper_ids: Set[str] = set()
    paper_texts: Dict[str, str] = {}
    paper_chunk_texts: Dict[str, List[str]] = {}

    for record in chunks:
        meta = record.get("metadata", {})
        paper = meta.get("paper")
        if not paper:
            continue
        paper_ids.add(paper)

        text = record.get("text", "")
        if not text:
            continue

        # For mentions: accumulate up to text_char_limit per paper
        current = paper_texts.get(paper, "")
        if len(current) < text_char_limit:
            remaining = max(text_char_limit - len(current), 0)
            paper_texts[paper] = current + "\n" + text[:remaining]

        # For references: keep ordered list of all chunk texts
        paper_chunk_texts.setdefault(paper, []).append(text)

    return paper_ids, paper_texts, paper_chunk_texts


def create_paper_nodes(driver: Driver, paper_ids: Set[str]) -> None:
    """MERGE one Paper node per file, with basic properties."""
    with driver.session() as session:
        for filename in sorted(paper_ids):
            path = str(Path("./papers") / filename)
            title_guess = Path(filename).stem
            session.run(
                """
                MERGE (p:Paper {id: $paper_id})
                SET p.title = COALESCE(p.title, $title),
                    p.filename = $filename,
                    p.path = $path
                """,
                paper_id=filename,
                title=title_guess,
                filename=filename,
                path=path,
            )


def load_entity_config() -> Dict[str, List[str]]:
    if not ENTITIES_CONFIG_PATH.exists():
        raise SystemExit(
            "Expected config/entities.yml. Create it before running build_kg.py."
        )
    with ENTITIES_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    # Ensure all values are lists of strings
    clean: Dict[str, List[str]] = {}
    for key, value in cfg.items():
        if isinstance(value, list):
            clean[key] = [str(v) for v in value]
    return clean


def create_mentions_edges(
    driver: Driver,
    paper_texts: Dict[str, str],
    entities_cfg: Dict[str, List[str]],
) -> None:
    """Create (Paper)-[:MENTIONS]->(Entity) edges based on simple substring matches."""
    with driver.session() as session:
        for paper, text in paper_texts.items():
            lower_text = text.lower()
            for etype, names in entities_cfg.items():
                for name in names:
                    if not name:
                        continue
                    if name.lower() in lower_text:
                        session.run(
                            """
                            MERGE (p:Paper {id: $paper_id})
                            MERGE (e:Entity {name: $name, type: $type})
                            MERGE (p)-[:MENTIONS]->(e)
                            """,
                            paper_id=paper,
                            name=name,
                            type=etype.rstrip("s"),  # plural key -> singular type
                        )


def base_id_from_filename(filename: str) -> str:
    """Strip .pdf and any arXiv-style version suffix (e.g. v2) for matching."""
    stem = Path(filename).stem
    # If name looks like 2307.09288v2 -> 2307.09288
    if "v" in stem and stem.split("v")[-1].isdigit():
        return stem.split("v")[0]
    return stem


def create_cites_edges(
    driver: Driver,
    paper_chunk_texts: Dict[str, List[str]],
    paper_ids: Set[str],
) -> None:
    """Best-effort creation of (Paper)-[:CITES]->(Paper) edges via references text."""
    # Precompute base IDs for each paper to match on in reference text.
    base_ids: Dict[str, str] = {p: base_id_from_filename(p) for p in paper_ids}

    with driver.session() as session:
        for paper, chunks in paper_chunk_texts.items():
            refs_started = False
            refs_text_parts: List[str] = []
            for text in chunks:
                lower = text.lower()
                if not refs_started and "references" in lower:
                    refs_started = True
                if refs_started:
                    refs_text_parts.append(text)
            if not refs_text_parts:
                continue
            refs_text_all = "\n".join(refs_text_parts).lower()

            src_id = paper
            for other in paper_ids:
                if other == paper:
                    continue
                key = base_ids.get(other, "")
                if key and key.lower() in refs_text_all:
                    session.run(
                        """
                        MATCH (src:Paper {id: $src_id})
                        MATCH (dst:Paper {id: $dst_id})
                        MERGE (src)-[:CITES]->(dst)
                        """,
                        src_id=src_id,
                        dst_id=other,
                    )


def main() -> None:
    chunks = load_chunks()
    paper_ids, paper_texts, paper_chunk_texts = collect_papers_and_texts(chunks)

    if not paper_ids:
        print("No papers found in chunks.jsonl; nothing to build in the KG.")
        return

    driver = get_driver()
    try:
        ensure_constraints(driver)
        create_paper_nodes(driver, paper_ids)

        print(f"Created/updated {len(paper_ids)} Paper nodes.")

        entities_cfg = load_entity_config()
        create_mentions_edges(driver, paper_texts, entities_cfg)
        print("Created MENTIONS edges based on config/entities.yml.")

        create_cites_edges(driver, paper_chunk_texts, paper_ids)
        print("Created best-effort CITES edges based on references sections.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()


