"""
RAG engine (from Project #1, trimmed to a search() the agent can call as a tool).
load PDFs -> clean -> chunk -> embed -> store -> search.
"""
import os
import re
import glob
from openai import OpenAI
from pypdf import PdfReader
import chromadb

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
DATA_DIR = os.getenv("DATA_DIR", "data")
DB_DIR = os.getenv("DB_DIR", "chroma_db")

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
_chroma = chromadb.PersistentClient(path=DB_DIR)
_collection = _chroma.get_or_create_collection("documents")


def _embed(text):
    return client.embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding


def _clean(text):
    out = []
    for ln in text.splitlines():
        l = " ".join(ln.split())
        if l and not re.fullmatch(r"page \d+( of \d+)?", l.lower()):
            out.append(l)
    return out


def _is_heading(line):
    l = line.strip()
    if not (3 <= len(l) <= 60) or l.endswith("."):
        return False
    letters = [c for c in l if c.isalpha()]
    mostly_caps = bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.7
    return mostly_caps or bool(re.match(r"^\d+[.\)]", l))


def _split(text, size=600, overlap=100):
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def _chunk(lines, source, page):
    sections, head, buf = [], "General", []
    for ln in lines:
        if _is_heading(ln):
            if buf:
                sections.append((head, " ".join(buf)))
            head, buf = ln, []
        else:
            buf.append(ln)
    if buf:
        sections.append((head, " ".join(buf)))
    out = []
    for head, text in sections:
        for piece in _split(text):
            out.append({"id": f"{source}-p{page}-{len(out)}",
                        "text": f"{head}: {piece}", "source": source, "page": page})
    return out


def count():
    return _collection.count()


def index_documents(force=False):
    global _collection
    if force:
        _chroma.delete_collection("documents")
        _collection = _chroma.get_or_create_collection("documents")
    if _collection.count() > 0:
        return
    chunks = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf"))):
        source = os.path.basename(path)
        for page_num, page in enumerate(PdfReader(path).pages, start=1):
            chunks.extend(_chunk(_clean(page.extract_text() or ""), source, page_num))
    if chunks:
        _collection.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=[_embed(c["text"]) for c in chunks],
            metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
        )


def search(query, k=3):
    """Return the k most relevant chunks as a list of {text, source, page}."""
    if _collection.count() == 0:
        return []
    res = _collection.query(query_embeddings=[_embed(query)], n_results=k)
    return [{"text": d, "source": m["source"], "page": m["page"]}
            for d, m in zip(res["documents"][0], res["metadatas"][0])]
