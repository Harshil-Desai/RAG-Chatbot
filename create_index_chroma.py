import os
import re
import pdfplumber
import warnings
import logging
import uuid
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

warnings.filterwarnings("ignore", message="Cannot set gray non-stroke color")

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
# ============ OPTIMIZED CONFIG ============
DATA_DIR = "./data"
INDEX_DIR = "./chroma_index"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
EMBED_MODEL = "nomic-embed-text"

PARENT_CHUNK_SIZE = 1600
PARENT_CHUNK_OVERLAP = 300
CHILD_CHUNK_SIZE = 500
CHILD_CHUNK_OVERLAP = 80

# Quality filters — relaxed for technical docs (tables, numbers, symbols)
MIN_CHUNK_LENGTH = 30
MAX_CHUNK_LENGTH = 3000    # Allow longer valid chunks (was 1500)
ALPHANUMERIC_RATIO = 0.25  # Relaxed from 0.5 — tables/specs have low ratio

# ============ TABLE EXTRACTION ============
def extract_tables_as_markdown(page) -> str:
    """Extract tables from a pdfplumber page and return them as markdown."""
    try:
        tables = page.extract_tables()
    except Exception:
        return ""
    if not tables:
        return ""

    md_blocks = []
    for table in tables:
        if not table or len(table) < 2:
            continue
        rows = []
        for row in table:
            cells = [str(cell or "").replace("\n", " ").strip() for cell in row]
            rows.append("| " + " | ".join(cells) + " |")
        if not rows:
            continue
        col_count = max(len(r.split("|")) - 2 for r in rows)
        separator = "| " + " | ".join(["---"] * col_count) + " |"
        rows.insert(1, separator)
        md_blocks.append("\n".join(rows))

    return "\n\n".join(md_blocks)


# ============ ENHANCED TEXT CLEANING ============
def clean_text(text: str) -> str:
    """Advanced text normalization for better embedding quality."""
    # Remove common PDF artifacts
    text = re.sub(r'\x00', '', text)  # Null bytes
    text = re.sub(r'[\x0c\x0b]', '', text)  # Form feeds
    
    # Normalize whitespace while preserving paragraph breaks
    text = re.sub(r' +', ' ', text)  # Multiple spaces -> single
    text = re.sub(r'\n{3,}', '\n\n', text)  # Excessive newlines
    
    # Remove common header/footer patterns
    text = re.sub(r'Page \d+ of \d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^\d+$', '', text, flags=re.MULTILINE)  # Standalone page numbers
    
    return text.strip()

def should_keep_chunk(chunk: str) -> bool:
    """Quality filter for chunks."""
    if len(chunk) < MIN_CHUNK_LENGTH:
        return False
    if len(chunk) > MAX_CHUNK_LENGTH:
        return False
    alphanumeric_ratio = sum(c.isalnum() for c in chunk) / len(chunk)
    if alphanumeric_ratio < ALPHANUMERIC_RATIO:
        return False
    return True

def deduplicate_chunks(chunks: List[Dict]) -> List[Dict]:
    """Remove exact and near-duplicate chunks."""
    seen_texts = set()
    unique_chunks = []
    
    for chunk in chunks:
        # Normalize for comparison
        normalized = chunk["text"].lower().strip()
        if normalized not in seen_texts and normalized:
            seen_texts.add(normalized)
            unique_chunks.append(chunk)
    
    return unique_chunks


def create_parent_child_chunks(text: str, source: str, page_num: int = 0,
                               parent_size: int = 1500, child_size: int = 500,
                               parent_overlap: int = 200, child_overlap: int = 80) -> List[Dict]:
    """
    Create hierarchical chunks with parent-child relationships.
    Returns list of dicts: {"text": str, "metadata": dict, "parent_text": Optional[str]}
    - parent chunks have metadata['chunk_type']='parent'
    - child chunks have metadata['chunk_type']='child' and metadata['parent_id']
    """
    results = []

    try:
        # Split into parents
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size,
            chunk_overlap=parent_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            length_function=len,
        )

        parent_texts = parent_splitter.split_text(text)

        for p_idx, p_text in enumerate(parent_texts):
            if not should_keep_chunk(p_text):
                continue

            parent_id = f"{source}_p{page_num + 1}_parent{p_idx}_{uuid.uuid4().hex[:8]}"
            parent_meta = extract_enhanced_metadata(source, page_num, p_idx, len(parent_texts))
            parent_meta.update({"chunk_id": parent_id, "chunk_type": "parent"})

            # Add parent record
            results.append({"text": p_text, "metadata": parent_meta, "parent_text": None})

            # Now split into children inside this parent
            child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=child_size,
                chunk_overlap=child_overlap,
                separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
                length_function=len,
            )

            child_texts = child_splitter.split_text(p_text)

            for c_idx, c_text in enumerate(child_texts):
                if not should_keep_chunk(c_text):
                    continue

                child_id = f"{source}_p{page_num + 1}_child{p_idx}_{c_idx}_{uuid.uuid4().hex[:8]}"
                child_meta = extract_enhanced_metadata(source, page_num, c_idx, len(child_texts))
                child_meta.update({
                    "chunk_id": child_id,
                    "chunk_type": "child",
                    "parent_id": parent_id,
                    # store a short parent preview for quick retrieval; full parent_text stored too
                    "parent_preview": p_text[:1000],
                    "parent_text": p_text
                })

                # Store child with parent_text included for quick parent retrieval
                results.append({"text": c_text, "metadata": child_meta, "parent_text": p_text})

    except Exception as e:
        logger.exception("Error creating parent-child chunks: %s", e)

    return results


def store_hierarchical_chunks(persist_directory: str, collection_name: str, chunks: List[Dict], embeddings) -> 'Chroma':
    """Store both parent and child chunks in Chroma vectorstore.
    Expects chunks list as returned by create_parent_child_chunks (dicts with text and metadata).
    Returns a Chroma vectorstore instance.
    """
    try:
        # Convert to texts/metadatas lists expected by Chroma
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]

        # Persist to chroma
        vs = Chroma.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

        logger.info("Stored %d hierarchical chunks (parents+children).", len(texts))
        return vs

    except Exception as e:
        logger.exception("Error storing hierarchical chunks to vectorstore: %s", e)
        raise


def retrieve_with_parents(vectorstore: 'Chroma', query: str, k: int = 5) -> List[Dict]:
    """Retrieve using child chunks but return parent chunks for LLM context.
    Strategy:
    - Search only child chunks (metadata filter)
    - Collect unique parent_texts from matched children and return those as results
    Returns list of dicts: {"parent_id": str, "parent_text": str, "matched_children": [child_metadata,...]}
    """
    try:
        # Retrieve child chunks
        child_hits = vectorstore.similarity_search(query, k=k, filter={"chunk_type": "child"})

        parents = {}
        for doc in child_hits:
            meta = getattr(doc, "metadata", {}) if hasattr(doc, "metadata") else doc.get("metadata", {})
            parent_id = meta.get("parent_id")
            parent_text = meta.get("parent_text") or meta.get("parent_preview")

            if not parent_id:
                # If child does not have parent_id (older backwards-compatible entries), treat child as parent candidate
                parent_id = meta.get("chunk_id")
                parent_text = doc.page_content if hasattr(doc, "page_content") else doc.get("text")

            if parent_id not in parents:
                parents[parent_id] = {"parent_id": parent_id, "parent_text": parent_text, "matched_children": []}

            parents[parent_id]["matched_children"].append(meta)

        # Return list of unique parents
        return list(parents.values())

    except Exception as e:
        logger.exception("Error during retrieval with parents: %s", e)
        return []

# ============ ENHANCED METADATA ============
def extract_enhanced_metadata(pdf_file: str, page_num: int, chunk_idx: int, total_chunks: int) -> Dict:
    """Create rich metadata for better filtering and debugging."""
    return {
        "source": pdf_file,
        "page": page_num + 1,
        "chunk_id": f"{pdf_file}_p{page_num + 1}_c{chunk_idx}",
        "chunk_index": chunk_idx,
        "total_chunks_in_page": total_chunks,
        "file_type": "pdf"
    }

# ============ MAIN PROCESSING ============
pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.pdf')]
if not pdf_files:
    print(f"❌ No PDF files found in {DATA_DIR}")
    exit(1)

print(f"📄 Found {len(pdf_files)} PDF files")

all_chunks = []

# Optimized splitter with better separators for QA content
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",      # Paragraph breaks (highest priority)
        "\n",        # Line breaks
        ". ",        # Sentence endings
        "? ",        # Question endings (important for QA!)
        "! ",        # Exclamation endings
        "; ",        # Clause breaks
        ", ",        # Comma breaks
        " ",         # Word breaks
        ""           # Character-level fallback
    ],
    length_function=len,
)

stats = {"total_pages": 0, "raw_chunks": 0, "filtered_chunks": 0, "errors": 0}

for pdf_file in pdf_files:
    file_path = os.path.join(DATA_DIR, pdf_file)
    print(f"➡ Processing {pdf_file}...")
    
    try:
        with pdfplumber.open(file_path) as pdf:
            stats["total_pages"] += len(pdf.pages)
            
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""

                # Append any tables as markdown so specs/data aren't lost
                table_md = extract_tables_as_markdown(page)
                if table_md:
                    page_text = page_text + "\n\n" + table_md if page_text else table_md

                if not page_text:
                    continue

                cleaned_text = clean_text(page_text)
                if not cleaned_text:
                    continue

                # Create hierarchical parent/child chunks for improved retrieval
                hc_chunks = create_parent_child_chunks(
                    cleaned_text,
                    source=pdf_file,
                    page_num=page_num,
                    parent_size=PARENT_CHUNK_SIZE,
                    child_size=CHILD_CHUNK_SIZE,
                    parent_overlap=PARENT_CHUNK_OVERLAP,
                    child_overlap=CHILD_CHUNK_OVERLAP,
                )

                stats["raw_chunks"] += len(hc_chunks)
                for c in hc_chunks:
                    # c is {"text":..., "metadata":..., "parent_text":...}
                    all_chunks.append({"text": c["text"], "metadata": c["metadata"]})
                    stats["filtered_chunks"] += 1

            print(f"  ✅ {len(pdf.pages)} pages → {stats['filtered_chunks']} quality chunks")
            
    except Exception as e:
        print(f"  ⚠ Error reading {pdf_file}: {e}")
        stats["errors"] += 1

if not all_chunks:
    print("❌ No text extracted from any PDFs.")
    exit(1)

# Deduplicate
print(f"🔍 Deduplicating chunks...")
all_chunks = deduplicate_chunks(all_chunks)

texts = [c["text"] for c in all_chunks]
metadatas = [c["metadata"] for c in all_chunks]

print(f"\n📊 Processing Statistics:")
print(f"  • Total pages: {stats['total_pages']}")
print(f"  • Raw chunks: {stats['raw_chunks']}")
print(f"  • After filtering: {stats['filtered_chunks']}")
print(f"  • After deduplication: {len(texts)}")
print(f"  • Errors: {stats['errors']}")
print(f"  • Avg chunk length: {sum(len(t) for t in texts) // len(texts)} chars")

# ============ EMBEDDING WITH VALIDATION ============
try:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    
    # Validate embedding model
    test_emb = embeddings.embed_documents(["test"])
    embedding_dim = len(test_emb[0])
    print(f"\n✨ Embedding model loaded")
    print(f"  • Model: {EMBED_MODEL}")
    print(f"  • Dimension: {embedding_dim}")
    
except Exception as e:
    print(f"❌ Error loading embedding model: {e}")
    exit(1)

# ============ BUILD VECTORSTORE ============
try:
    logger.info("Building Chroma vectorstore...")

    # Store hierarchical chunks (parents + children)
    vectorstore = store_hierarchical_chunks(
        persist_directory=INDEX_DIR,
        collection_name="optimized_rag_collection",
        chunks=all_chunks,
        embeddings=embeddings,
    )

    logger.info("Index built at '%s'", INDEX_DIR)
    logger.info("  • Total documents indexed: %d", len(all_chunks))

    # Test retrieval using parent-aware method
    logger.info("Testing retrieval with parents...")
    parent_results = retrieve_with_parents(vectorstore, "test query", k=3)
    logger.info("  • Parent retrieval returned %d parent groups", len(parent_results))

except Exception as e:
    logger.exception("Error creating vectorstore: %s", e)
    exit(1)