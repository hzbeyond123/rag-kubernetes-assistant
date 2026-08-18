from pathlib import Path
from pypdf import PdfReader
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

def read_pdf(pdf_path):
    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=CHROMA_DIR)

collection = client.get_or_create_collection(
    name="documents_pdf"
)

all_chunks = []
all_ids = []

# TXT
for file in Path(DOCS_DIR).glob("*.txt"):

    text = file.read_text(encoding="utf-8")

    chunks = split_text(text)

    for i, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        all_ids.append(f"{file.stem}_{i}")

# PDF
for file in Path(DOCS_DIR).glob("*.pdf"):

    text = read_pdf(file)

    chunks = split_text(text)

    for i, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        all_ids.append(f"{file.stem}_{i}")

print(f"Total chunks: {len(all_chunks)}")

embeddings = model.encode(all_chunks).tolist()

collection.upsert(
    ids=all_ids,
    documents=all_chunks,
    embeddings=embeddings
)

print("Done!")