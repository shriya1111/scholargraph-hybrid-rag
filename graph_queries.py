import os
import argparse
from pathlib import Path
from typing import Tuple

from neo4j import GraphDatabase, Driver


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
        break


def get_neo4j_env() -> Tuple[str, str, str]:
    load_env_from_file()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise SystemExit(
            "NEO4J_PASSWORD is required.\n"
            "Set NEO4J_PASSWORD in your env or .env / env file before running graph_queries.py."
        )
    return uri, user, password


def get_driver() -> Driver:
    uri, user, password = get_neo4j_env()
    return GraphDatabase.driver(uri, auth=(user, password))


def neighbors(driver: Driver, paper_id: str) -> None:
    """Print citation neighbors and mentioned entities for a Paper."""
    with driver.session() as session:
        print(f"Neighbors for Paper id='{paper_id}':\n")

        # Outgoing citations
        out = session.run(
            """
            MATCH (p:Paper {id: $pid})-[:CITES]->(q:Paper)
            RETURN q.id AS id, q.title AS title
            ORDER BY id
            """,
            pid=paper_id,
        )
        rows = list(out)
        print("Cites (outgoing):")
        if not rows:
            print("  (none)")
        else:
            for r in rows:
                title = r["title"] or r["id"]
                print(f"  -> {r['id']} | {title}")
        print()

        # Incoming citations
        inc = session.run(
            """
            MATCH (p:Paper {id: $pid})<-[:CITES]-(q:Paper)
            RETURN q.id AS id, q.title AS title
            ORDER BY id
            """,
            pid=paper_id,
        )
        rows = list(inc)
        print("Cited by (incoming):")
        if not rows:
            print("  (none)")
        else:
            for r in rows:
                title = r["title"] or r["id"]
                print(f"  <- {r['id']} | {title}")
        print()

        # Mentioned entities
        ents = session.run(
            """
            MATCH (p:Paper {id: $pid})-[:MENTIONS]->(e:Entity)
            RETURN e.name AS name, e.type AS type
            ORDER BY type, name
            """,
            pid=paper_id,
        )
        rows = list(ents)
        print("Mentions entities:")
        if not rows:
            print("  (none)")
        else:
            for r in rows:
                print(f"  {r['name']} ({r['type']})")


def papers_by_entity(driver: Driver, name: str) -> None:
    """Print papers that mention a given entity name (any type)."""
    with driver.session() as session:
        result = session.run(
            """
            MATCH (p:Paper)-[:MENTIONS]->(e:Entity)
            WHERE toLower(e.name) = toLower($name)
            RETURN DISTINCT p.id AS id, p.title AS title, e.type AS type
            ORDER BY id
            """,
            name=name,
        )
        rows = list(result)
        print(f"Papers mentioning '{name}':")
        if not rows:
            print("  (none)")
        else:
            for r in rows:
                title = r["title"] or r["id"]
                print(f"  {r['id']} | {title}  [type={r['type']}]")


def shortest_path(driver: Driver, src: str, dst: str) -> None:
    """Print a shortest citation path between two papers, if any."""
    with driver.session() as session:
        result = session.run(
            """
            MATCH (a:Paper {id: $src}), (b:Paper {id: $dst})
            MATCH p = shortestPath((a)-[:CITES*..5]-(b))
            RETURN [n IN nodes(p) | n.id] AS ids
            """,
            src=src,
            dst=dst,
        )
        record = result.single()
        if not record:
            print(f"No citation path (≤5 hops) between '{src}' and '{dst}'.")
            return
        ids = record["ids"]
        print("Shortest citation path:")
        print("  " + "  ->  ".join(ids))


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple Neo4j KG queries for ScholarGraph-MVP.")
    sub = parser.add_subparsers(dest="command", required=True)

    n_parser = sub.add_parser("neighbors", help="Show citation neighbors and entities for a paper.")
    n_parser.add_argument("--paper_id", required=True, help="Paper id (filename, e.g. 2307.09288v2.pdf)")

    e_parser = sub.add_parser("papers_by_entity", help="List papers mentioning a given entity.")
    e_parser.add_argument("--name", required=True, help="Entity name, e.g. 'RAG' or 'SQuAD'")

    sp_parser = sub.add_parser("shortest_path", help="Find shortest citation path between two papers.")
    sp_parser.add_argument("--src", required=True, help="Source paper id (filename).")
    sp_parser.add_argument("--dst", required=True, help="Destination paper id (filename).")

    args = parser.parse_args()

    driver = get_driver()
    try:
        if args.command == "neighbors":
            neighbors(driver, args.paper_id)
        elif args.command == "papers_by_entity":
            papers_by_entity(driver, args.name)
        elif args.command == "shortest_path":
            shortest_path(driver, args.src, args.dst)
    finally:
        driver.close()


if __name__ == "__main__":
    main()


