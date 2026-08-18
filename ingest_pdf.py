from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb


# ==========================================
# Configuration
# ==========================================

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"

COLLECTION_NAME = "documents_pdf"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# ==========================================
# Text Chunking
# ==========================================

def split_text(text):

    chunks = []

    start = 0

    step = CHUNK_SIZE - CHUNK_OVERLAP

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += step

    return chunks


# ==========================================
# Load Embedding Model
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# Connect to ChromaDB
# ==========================================

client = chromadb.PersistentClient(
    path=CHROMA_DIR
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# ==========================================
# Storage
# ==========================================

all_chunks = []

all_ids = []

all_metadatas = []


# ==========================================
# Process TXT Files
# ==========================================

for file in sorted(
    Path(DOCS_DIR).glob("*.txt")
):

    print(f"Loading TXT: {file.name}")

    text = file.read_text(
        encoding="utf-8"
    )

    chunks = split_text(text)

    for chunk_id, chunk in enumerate(chunks):

        all_chunks.append(chunk)

        all_ids.append(
            f"{file.stem}_txt_{chunk_id}"
        )

        all_metadatas.append(
            {
                "source": file.name,
                "type": "txt",
                "chunk_id": chunk_id
            }
        )


# ==========================================
# Process PDF Files
# ==========================================

for file in sorted(
    Path(DOCS_DIR).glob("*.pdf")
):

    print(f"Loading PDF: {file.name}")

    reader = PdfReader(file)

    document_chunk_id = 0

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        page_text = page.extract_text()

        if not page_text:
            continue

        page_text = page_text.strip()

        chunks = split_text(
            page_text
        )

        for chunk in chunks:

            all_chunks.append(chunk)

            all_ids.append(
                f"{file.stem}_page_{page_number}_chunk_{document_chunk_id}"
            )

            all_metadatas.append(
                {
                    "source": file.name,
                    "type": "pdf",
                    "page": page_number,
                    "chunk_id": document_chunk_id
                }
            )

            document_chunk_id += 1


# ==========================================
# Check Documents
# ==========================================

print(
    f"\nTotal chunks: {len(all_chunks)}"
)

print(
    f"Total metadata: {len(all_metadatas)}"
)


# ==========================================
# Generate Embeddings
# ==========================================

print("\nCreating embeddings...")

embeddings = model.encode(
    all_chunks,
    show_progress_bar=True
).tolist()


# ==========================================
# Store in ChromaDB
# ==========================================

# ==========================================
# Store in ChromaDB in Batches
# ==========================================

BATCH_SIZE = 5000

print("\nSaving to ChromaDB...")

for start in range(0, len(all_chunks), BATCH_SIZE):

    end = min(
        start + BATCH_SIZE,
        len(all_chunks)
    )

    print(
        f"Saving chunks {start} - {end} "
        f"of {len(all_chunks)}"
    )

    collection.upsert(
        ids=all_ids[start:end],
        documents=all_chunks[start:end],
        embeddings=embeddings[start:end],
        metadatas=all_metadatas[start:end]
    )


# ==========================================
# Finished
# ==========================================

print("\n================================")
print("DONE")
print("================================")

print(
    f"Collection: {COLLECTION_NAME}"
)

print(
    f"Total chunks: {len(all_chunks)}"
)