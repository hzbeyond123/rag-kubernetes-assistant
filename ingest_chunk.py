from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

def split_text(text):

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunks.append(text[start:end])

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=CHROMA_DIR)

collection = client.get_or_create_collection(
    name="documents_chunked"
)

all_chunks = []
all_ids = []
all_metadatas =[]

for file in Path(DOCS_DIR).glob("*.txt"):

    text = file.read_text(encoding="utf-8")

    chunks = split_text(text)

    print(f"{file.name}: {len(chunks)} chunks")

    for i, chunk in enumerate(chunks):

        all_chunks.append(chunk)

        all_ids.append(f"{file.stem}_{i}")

        all_metadatas.append({
            "source": file.name,
            "chunk_id": i
        })

print(f"\nTotal chunks: {len(all_chunks)}")

embeddings = model.encode(all_chunks).tolist()

collection.upsert(
    ids=all_ids,
    documents=all_chunks,
    embeddings=embeddings,
    metadatas=all_metadatas
)

print("Done!")