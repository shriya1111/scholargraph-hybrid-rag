from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from neo4j import Driver
import yaml


CONFIG_DIR = Path("./config")
ENTITIES_CONFIG_PATH = CONFIG_DIR / "entities.yml"


def load_entity_config() -> Optional[Dict[str, List[str]]]:
    """Load config/entities.yml if present, otherwise return None."""
    if not ENTITIES_CONFIG_PATH.exists():
        return None
    with ENTITIES_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    clean: Dict[str, List[str]] = {}
    for key, value in cfg.items():
        if isinstance(value, list):
            clean[key] = [str(v) for v in value]
    return clean or None


def detect_graph_intent(
    question: str, entities_cfg: Optional[Dict[str, List[str]]]
) -> Tuple[bool, List[str]]:
    """Heuristic: decide whether to also use the KG and which entities are mentioned."""
    q = question.lower()
    graph_keywords = [
        "cite",
        "cited",
        "citation",
        "references",
        "graph",
        "path",
        "connected",
        "built on",
        "build on",
        "who built on",
        "which papers mention",
        "papers mentioning",
    ]
    use_graph = any(k in q for k in graph_keywords)

    matched_entities: List[str] = []
    if entities_cfg:
        for _, names in entities_cfg.items():
            for name in names:
                if name and name.lower() in q:
                    matched_entities.append(name)
    # If the user mentions known entities and talks about papers, lean towards graph usage.
    if matched_entities and ("paper" in q or "papers" in q):
        use_graph = True

    # Deduplicate entities
    matched_entities = sorted(set(matched_entities))
    return use_graph, matched_entities


def kg_neighbors_for_paper(driver: Driver, paper_id: str) -> Dict[str, Any]:
    """Return outgoing/incoming citations and mentioned entities for a Paper."""
    data: Dict[str, Any] = {"cites": [], "cited_by": [], "entities": []}
    with driver.session() as session:
        out = session.run(
            """
            MATCH (p:Paper {id: $pid})-[:CITES]->(q:Paper)
            RETURN q.id AS id, q.title AS title
            ORDER BY id
            """,
            pid=paper_id,
        )
        data["cites"] = [{"id": r["id"], "title": r["title"]} for r in out]

        inc = session.run(
            """
            MATCH (p:Paper {id: $pid})<-[:CITES]-(q:Paper)
            RETURN q.id AS id, q.title AS title
            ORDER BY id
            """,
            pid=paper_id,
        )
        data["cited_by"] = [{"id": r["id"], "title": r["title"]} for r in inc]

        ents = session.run(
            """
            MATCH (p:Paper {id: $pid})-[:MENTIONS]->(e:Entity)
            RETURN e.name AS name, e.type AS type
            ORDER BY type, name
            """,
            pid=paper_id,
        )
        data["entities"] = [{"name": r["name"], "type": r["type"]} for r in ents]

    return data


def kg_papers_by_entities(
    driver: Driver, entity_names: List[str]
) -> Dict[str, List[Dict[str, Any]]]:
    """Return papers mentioning each given entity name."""
    results: Dict[str, List[Dict[str, Any]]] = {}
    with driver.session() as session:
        for name in entity_names:
            query_res = session.run(
                """
                MATCH (p:Paper)-[:MENTIONS]->(e:Entity)
                WHERE toLower(e.name) = toLower($name)
                RETURN DISTINCT p.id AS id, p.title AS title, e.type AS type
                ORDER BY id
                """,
                name=name,
            )
            papers = [
                {"id": r["id"], "title": r["title"], "type": r["type"]}
                for r in query_res
            ]
            results[name] = papers
    return results


def print_graph_context_for_paper(
    paper_id: str, neighbors: Dict[str, Any]
) -> None:
    print(f"\nGraph context for paper: {paper_id}")

    cites = neighbors.get("cites", [])
    print("  Cites:")
    if not cites:
        print("    (none)")
    else:
        for r in cites:
            title = r["title"] or r["id"]
            print(f"    -> {r['id']} | {title}")

    cited_by = neighbors.get("cited_by", [])
    print("  Cited by:")
    if not cited_by:
        print("    (none)")
    else:
        for r in cited_by:
            title = r["title"] or r["id"]
            print(f"    <- {r['id']} | {title}")

    ents = neighbors.get("entities", [])
    print("  Mentions entities:")
    if not ents:
        print("    (none)")
    else:
        for e in ents:
            print(f"    {e['name']} ({e['type']})")


def print_entity_based_papers(entity_results: Dict[str, List[Dict[str, Any]]]) -> None:
    if not entity_results:
        return
    print("\nGraph entity matches:")
    for name, papers in entity_results.items():
        print(f"  Papers mentioning '{name}':")
        if not papers:
            print("    (none)")
        else:
            for p in papers:
                title = p["title"] or p["id"]
                print(f"    {p['id']} | {title}  [type={p['type']}]")


