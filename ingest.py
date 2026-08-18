from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

# ==========================
# Configuration
# ==========================

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"

# ==========================
# Load Embedding Model
# ==========================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================
# Connect ChromaDB
# ==========================

client = chromadb.PersistentClient(path=CHROMA_DIR)

collection = client.get_or_create_collection(
    name="documents"
)

# ==========================
# Read Documents
# ==========================

documents = []
ids = []

for file in Path(DOCS_DIR).glob("*.txt"):

    print(f"Loading: {file.name}")

    text = file.read_text(encoding="utf-8")

    documents.append(text)

    ids.append(file.stem)

print(f"\nLoaded {len(documents)} documents")

# ==========================
# Generate Embeddings
# ==========================

print("Creating embeddings...")

embeddings = model.encode(documents).tolist()

# ==========================
# Store in ChromaDB
# ==========================

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

print("\nDone!")
print("Saved into ChromaDB")