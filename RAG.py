import glob
import hashlib
import os
from pathlib import Path
import uuid
from google import genai
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from main import Rag_Settings

# 1. Initialize Settings & Clients
settings = Rag_Settings()

qdrant = QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
)

embed_model = SentenceTransformer(settings.embedding_model)
llm_client = genai.Client(api_key=settings.gemini_api_key)


# 2. Helpers
def file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def chunk_words(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def extract_pdf_text(filepath: str) -> str:
    """Extract text from PDF using pypdf, falling back to pymupdf if needed."""
    text = ""
    try:
        reader = PdfReader(filepath)
        pages, bad = [], 0
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
                bad += 1
        if bad:
            print(f"  {bad} unreadable page(s) in {os.path.basename(filepath)}")
        text = "\n".join(pages)
        if len(text.split()) > 200:
            return text
    except Exception as e:
        print(f"  pypdf failed on {os.path.basename(filepath)}: {e}")

    try:
        import pymupdf
        with pymupdf.open(filepath) as doc:
            return "\n".join(page.get_text() for page in doc)
    except Exception as e:
        print(f"  pymupdf failed on {os.path.basename(filepath)}: {e}")
        return text


def extract_text_from_file(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    elif ext == ".pdf":
        return extract_pdf_text(filepath)
    return ""


# 3. Indexing Pipeline
def index_documents(data_dir: str | None = None) -> int:
    source_dir = data_dir or settings.data_dir

    # Fallback to alternate spelling if the path does not exist
    if not os.path.exists(source_dir):
        if "Knowledgebase" in source_dir:
            alt = source_dir.replace("Knowledgebase", "Knowledegebase")
            if os.path.exists(alt):
                source_dir = alt
        elif "Knowledegebase" in source_dir:
            alt = source_dir.replace("Knowledegebase", "Knowledgebase")
            if os.path.exists(alt):
                source_dir = alt

    # Gather supported files (.txt, .pdf, .md) both at root and recursively
    supported_patterns = ["*.txt", "*.pdf", "*.md"]
    files = []
    for pat in supported_patterns:
        files.extend(glob.glob(os.path.join(source_dir, pat)))
        files.extend(glob.glob(os.path.join(source_dir, "**", pat), recursive=True))
    files = sorted(list(set(files)))

    # Deduplicate files by content hash
    seen, unique_files = set(), []
    for f in files:
        h = file_hash(f)
        if h in seen:
            print(f"Skipping duplicate: {os.path.basename(f)}")
            continue
        seen.add(h)
        unique_files.append(f)
    files = unique_files

    if not files:
        print(f"No supported documents (.txt, .pdf, .md) found in {source_dir}")
        if os.path.exists(source_dir):
            items = os.listdir(source_dir)
            if items:
                print(f"Items found in folder: {items}")
            else:
                print("The directory is currently empty.")
        else:
            print(f"Directory {source_dir} does not exist.")
        return 0

    all_chunks = []
    for filepath in files:
        try:
            text = extract_text_from_file(filepath)
            chunks = chunk_words(text)
            for i, chunk in enumerate(chunks):
                if chunk.strip():
                    all_chunks.append({
                        "text": chunk,
                        "source": os.path.basename(filepath),
                        "chunk_index": i,
                    })
            print(f"Loaded {len(chunks)} chunks from: {os.path.basename(filepath)}")
        except Exception as e:
            print(f"Warning: Failed to read {filepath}: {e}")

    if not all_chunks:
        print(f"No text chunks could be extracted from files in {source_dir}")
        return 0

    texts_to_embed = [item["text"] for item in all_chunks]
    vectors = embed_model.encode(texts_to_embed, normalize_embeddings=True)

    # Create collection if it doesn't already exist
    if not qdrant.collection_exists(settings.qdrant_collection):
        qdrant.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
        )

    # Deterministic UUID per chunk for idempotent re-indexing
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{item['source']}::{item['chunk_index']}")),
            vector=vector.tolist(),
            payload={
                "text": item["text"],
                "source": item["source"],
                "chunk_index": item["chunk_index"],
            },
        )
        for vector, item in zip(vectors, all_chunks)
    ]

    qdrant.upsert(collection_name=settings.qdrant_collection, points=points)
    print(f"Indexed {len(points)} chunks into Qdrant collection '{settings.qdrant_collection}'.")
    return len(points)


# 4. Retrieval Helper for API routes
def retrieve_relevant_chunks(query: str, top_k: int = 3) -> list[dict]:
    query_vector = embed_model.encode(query, normalize_embeddings=True).tolist()
    search_result = qdrant.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=top_k,
    )
    return [
        {"score": hit.score, "text": hit.payload["text"], "source": hit.payload["source"]}
        for hit in search_result.points
    ]


if __name__ == "__main__":
    # Runs indexing only when executed directly (e.g., `python RAG.py`)
    index_documents()

questions = [
    "How does automation affect wage inequality?",
    # add 4 more from papers you've read
]
for q in questions:
    print("\nQ:", q)
    for hit in retrieve_relevant_chunks(q, top_k=3):
        print(f"  {hit['score']:.3f}  [{hit['source']}]  {hit['text'][:150]}...")