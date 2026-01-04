from flask import Flask, request, jsonify
from flask_cors import CORS
import os

from vector_rag.pdf_loader import load_pdf_text as load_vector_pdf
from vector_rag.chunker import chunk_text
from vector_rag.vector_store import build_faiss, save_faiss, search_faiss

from kg_rag.pdf_loader import load_pdf_text as load_kg_pdf
from kg_rag.kg_builder import extract_entities_and_relations
from kg_rag.neo4j_store import Neo4jStore

from langchain_openai import ChatOpenAI

# ----------------------------
# APP SETUP
# ----------------------------
app = Flask(__name__)
CORS(app)   # <-- THIS ENABLES CORS

# ----------------------------
# ENV VARIABLES
# ----------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
NEO4J_URI = os.environ.get("NEO4J_URI")
NEO4J_USER = os.environ.get("NEO4J_USER")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD")

# ----------------------------
# LLM
# ----------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    api_key=OPENAI_API_KEY
)

# ----------------------------
# NEO4J
# ----------------------------
neo4j_store = Neo4jStore(
    uri=NEO4J_URI,
    user=NEO4J_USER,
    password=NEO4J_PASSWORD
)

# ----------------------------
# VECTOR RAG ENDPOINTS
# ----------------------------

@app.route("/upload/vector", methods=["POST"])
def upload_vector():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "PDF file missing"}), 400

    text = load_vector_pdf(file)
    chunks = chunk_text(text)

    index = build_faiss(chunks, OPENAI_API_KEY)
    save_faiss(index, chunks)

    return jsonify({
        "status": "Vector DB created",
        "chunks": len(chunks)
    })


@app.route("/query/vector", methods=["POST"])
def query_vector():
    data = request.json
    query = data.get("query")

    if not query:
        return jsonify({"error": "Query missing"}), 400

    docs = search_faiss(query, OPENAI_API_KEY)
    context = "\n".join(docs)

    response = llm.invoke(
        f"Answer ONLY using this context:\n{context}\n\nQuestion: {query}"
    )

    return jsonify({"answer": response.content})

# ----------------------------
# KG RAG ENDPOINTS
# ----------------------------

@app.route("/upload/kg", methods=["POST"])
def upload_kg():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "PDF file missing"}), 400

    text = load_kg_pdf(file)
    triples = extract_entities_and_relations(text)

    neo4j_store.clear()
    for e1, r, e2 in triples:
        neo4j_store.add_relation(e1, r, e2)

    return jsonify({
        "status": "Knowledge Graph created",
        "triples": len(triples)
    })


@app.route("/query/kg", methods=["GET"])
def query_kg():
    entity = request.args.get("entity")
    if not entity:
        return jsonify({"error": "Entity missing"}), 400

    results = neo4j_store.query_entity(entity)

    relations = [
        f"{r['source']} -[{r['relation']}]-> {r['target']}"
        for r in results
    ]

    return jsonify({
        "entity": entity,
        "relations": relations
    })

# ----------------------------
# HEALTH CHECK (IMPORTANT)
# ----------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})
