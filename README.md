## ScholarGraph-MVP

Search over research PDFs.

- **Vector search**: local MiniLM embeddings (CPU) + Pinecone for semantic similarity.
- **Knowledge graph**: Neo4j with `Paper` and `Entity` nodes, `CITES` and `MENTIONS` edges.
- **CLI only**: no UI, just a few Python scripts.

---

## Setup

1. **Install dependencies**

```bash
pip install -r requirements.txt
```

2. **Environment**

Create a `.env` file in the project root:

```bash
PINECONE_API_KEY="YOUR_PINECONE_API_KEY"
PINECONE_ENV="gcp-starter"          # or use PINECONE_HOST for serverless
PINECONE_INDEX="scholargraph-mvp"
PINECONE_NAMESPACE="default"

NEO4J_URI="enter_url_connection"
NEO4J_USER="neo4j"
NEO4J_PASSWORD="YOUR_NEO4J_PASSWORD"
```

3. **Add PDFs**

```bash
mkdir -p papers
# add up to 10 PDFs into ./papers
```

---

## Commands

### 1) Ingest PDFs and index in Pinecone

```bash
python ingest_and_index.py
```

What it does:

- Reads PDFs from `./papers` (10 papers given already).
- Extracts text, chunks into ~1500-char pieces.
- Embeds with `sentence-transformers/all-MiniLM-L6-v2`.
- Upserts to Pinecone and writes `data/chunks.jsonl`.

### 2) Build the Neo4j knowledge graph

Make sure your Neo4j DB is running locally, then:

```bash
python build_kg.py
```

What it does:

- Creates `Paper` and `Entity` nodes.
- Adds `MENTIONS` edges using `config/entities.yml`.
- Adds best-effort `CITES` edges from references text.

### 3) Ask questions (vector or hybrid)

Vector-only:

```bash
python ask.py "your question" --top_k 6 --mode vector
```

Auto / hybrid (vector + optional KG context):

```bash
python ask.py "your question" --top_k 6
```

Output:

- Ranked vector matches with snippets and sources.
- In auto mode, optionally extra KG info:
  - citation neighbors of the top paper
  - papers mentioning relevant entities (e.g. RAG, SQuAD, etc.).
