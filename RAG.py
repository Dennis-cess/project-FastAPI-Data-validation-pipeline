import glob
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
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

PARENTS_STORE_FILE = Path(__file__).resolve().parent / "parents_store.json"


# 2. Helpers
def file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_parents_store(store: Dict[str, Any], filepath: Path = PARENTS_STORE_FILE) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)


def load_parents_store(filepath: Path = PARENTS_STORE_FILE) -> Dict[str, Any]:
    if filepath.exists():
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


class SmallToBigChunker:
    """
    Production-ready Small-to-Big (Parent-Document) Chunker with Metadata Tagging.
    Splits text into Parent Chunks (for LLM context) and Child Chunks (for vector search indexing).
    """

    def __init__(
        self,
        parent_chunk_size: int = 500,
        parent_overlap: int = 50,
        child_chunk_size: int = 150,
        child_overlap: int = 25,
    ):
        self.parent_size = parent_chunk_size
        self.parent_overlap = parent_overlap
        self.child_size = child_chunk_size
        self.child_overlap = child_overlap

    def _split_words(self, text: str, size: int, overlap: int) -> List[Tuple[str, int, int]]:
        """
        Split text into overlapping word chunks with start/end word indices.
        Used for both parent and child chunking.
        """
        step = size - overlap
        if step <= 0:
            raise ValueError("Chunk size must be greater than overlap.")

        words = text.split()
        if not words:
            return []

        chunks = []
        for start in range(0, len(words), step):
            chunk_words = words[start : start + size]
            chunk_text = " ".join(chunk_words)
            chunks.append((chunk_text, start, start + len(chunk_words)))
            if start + size >= len(words):
                break
        return chunks

    def process_document(
        self,
        text: str,
        doc_id: str,
        title: str = "",
        source_file: str = "",
        metadata_extra: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        Process a document string into:
        1. Parent chunks indexed by parent_id (stored in local store/DB)
        2. Child chunks ready for vector DB payload upsert
        """
        metadata_extra = metadata_extra or {}
        parent_blocks = self._split_words(
            text=text,
            size=self.parent_size,
            overlap=self.parent_overlap,
        )

        parents_dict: Dict[str, Any] = {}
        child_chunks: List[Dict[str, Any]] = []

        for p_idx, (p_text, p_start, p_end) in enumerate(parent_blocks):
            parent_id = f"{doc_id}_P{p_idx + 1:03d}"

            # Store parent chunk for generation context
            parents_dict[parent_id] = {
                "doc_id": doc_id,
                "parent_id": parent_id,
                "text": p_text,
                "metadata": {
                    "title": title,
                    "source_file": source_file,
                    "parent_chunk_index": p_idx,
                    "total_parent_chunks": len(parent_blocks),
                    "word_count": len(p_text.split()),
                    "word_start": p_start,
                    "word_end": p_end,
                },
                **metadata_extra,
            }

            # Split parent chunk into child chunks
            child_blocks = self._split_words(
                text=p_text,
                size=self.child_size,
                overlap=self.child_overlap,
            )

            for c_idx, (c_text, c_start, c_end) in enumerate(child_blocks):
                child_id = f"{parent_id}_C{c_idx + 1:03d}"

                # Child chunk payload for vector DB indexing
                child_chunk = {
                    "child_id": child_id,
                    "parent_id": parent_id,
                    "doc_id": doc_id,
                    "text": c_text,
                    "metadata": {
                        "parent_id": parent_id,
                        "child_id": child_id,
                        "title": title,
                        "source_file": source_file,
                        "parent_chunk_index": p_idx,
                        "chunk_index": c_idx,
                        "total_parent_chunks": len(parent_blocks),
                        "total_child_chunks": len(child_blocks),
                        "word_count": len(c_text.split()),
                        "word_start": c_start,
                        "word_end": c_end,
                        "parent_word_start": p_start,
                        "parent_word_end": p_end,
                    },
                    **metadata_extra,
                }
                child_chunks.append(child_chunk)

        return {
            "doc_id": doc_id,
            "document_title": title,
            "parents_chunks": parents_dict,
            "child_chunks": child_chunks,
            "stats": {
                "total_parents": len(parents_dict),
                "total_children": len(child_chunks),
                "source_file": source_file,
            },
        }


def format_prompt_context(
    retrieved_child_hits: List[Dict[str, Any]],
    parents_store: Dict[str, Any],
) -> str:
    """Format retrieved child chunks and their parent documents into a single context string for the LLM."""
    formatted = []
    seen_parent_ids = set()

    for hit in retrieved_child_hits:
        p_id = hit.get("parent_id")
        if not p_id or p_id in seen_parent_ids:
            continue
        seen_parent_ids.add(p_id)

        parent_object = parents_store.get(p_id)
        if parent_object:
            meta = parent_object.get("metadata", {})
            document_title = meta.get("title", parent_object.get("title", "Unknown Document"))
            source_file = meta.get("source_file", parent_object.get("source_file", "Unknown Source"))
            passage_text = parent_object.get("text", "")
            parent_chunk_idx = meta.get("parent_chunk_index", 0)

            formatted.append(
                f"<DOCUMENT>\n"
                f"  <title> {document_title} </title>\n"
                f"  <source> {source_file} </source>\n"
                f"  <passage_number> {parent_chunk_idx + 1} </passage_number>\n"
                f"  <text> {passage_text} </text>\n"
                f"</DOCUMENT>"
            )

    return "\n".join(formatted)


# ---------Extract Text from Documents ---------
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

    chunker = SmallToBigChunker()
    all_parents: Dict[str, Any] = {}
    all_child_chunks: List[Dict[str, Any]] = []

    for idx, filepath in enumerate(files):
        try:
            text = extract_text_from_file(filepath)
            filename = os.path.basename(filepath)
            doc_id = f"doc_{idx + 1:03d}_{Path(filepath).stem[:20]}"
            doc_result = chunker.process_document(
                text=text,
                doc_id=doc_id,
                title=Path(filepath).stem,
                source_file=filename,
            )
            all_parents.update(doc_result["parents_chunks"])
            all_child_chunks.extend(doc_result["child_chunks"])
            print(
                f"Processed {filename}: {doc_result['stats']['total_parents']} parent chunks, "
                f"{doc_result['stats']['total_children']} child chunks."
            )
        except Exception as e:
            print(f"Warning: Failed to process {filepath}: {e}")

    if not all_child_chunks:
        print(f"No text chunks could be extracted from files in {source_dir}")
        return 0

    # Persist parent chunks for LLM context retrieval
    save_parents_store(all_parents)
    print(f"Saved {len(all_parents)} parent chunks to {PARENTS_STORE_FILE.name}")

    texts_to_embed = [item["text"] for item in all_child_chunks]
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
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, item["child_id"])),
            vector=vector.tolist(),
            payload={
                "child_id": item["child_id"],
                "parent_id": item["parent_id"],
                "doc_id": item["doc_id"],
                "text": item["text"],
                "metadata": item["metadata"],
            },
        )
        for vector, item in zip(vectors, all_child_chunks)
    ]

    qdrant.upsert(collection_name=settings.qdrant_collection, points=points)
    print(f"Indexed {len(points)} child chunks into Qdrant collection '{settings.qdrant_collection}'.")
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
        {
            "score": hit.score,
            "child_id": hit.payload.get("child_id"),
            "parent_id": hit.payload.get("parent_id"),
            "text": hit.payload.get("text"),
            "source": hit.payload.get("metadata", {}).get("source_file", "unknown"),
        }
        for hit in search_result.points
    ]


def ask_rag(question: str, top_k: int = 3) -> str:
    """End-to-end RAG query: retrieves child chunks, fetches parent contexts, and queries Gemini."""
    hits = retrieve_relevant_chunks(question, top_k=top_k)
    parents_store = load_parents_store()
    context = format_prompt_context(hits, parents_store)
    prompt = (
        f"You are a helpful assistant. Use the following document context to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    response = llm_client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    # 1. Run indexing
    index_documents()

    # 2. Test query questions
    questions = [
        "How does automation affect wage inequality?",
    ]
    for q in questions:
        print("\nQ:", q)
        for hit in retrieve_relevant_chunks(q, top_k=3):
            print(f"  {hit['score']:.3f}  [{hit['source']}]  {hit['text'][:150]}...")
