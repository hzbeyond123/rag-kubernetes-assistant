import chromadb


CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "documents_pdf"


# ==========================================
# Connect to ChromaDB
# ==========================================

client = chromadb.PersistentClient(
    path=CHROMA_DIR
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# ==========================================
# Get Data
# ==========================================

results = collection.get(
    limit=20,
    include=["documents", "metadatas"]
)


# ==========================================
# Display Metadata
# ==========================================

print("\n================================")
print("Metadata Verification")
print("================================\n")


for doc, meta in zip(
    results["documents"],
    results["metadatas"]
):

    print("SOURCE:", meta.get("source"))
    print("TYPE:", meta.get("type"))

    if meta.get("type") == "pdf":
        print("PAGE:", meta.get("page"))

    print("CHUNK:", meta.get("chunk_id"))

    print("TEXT:")
    print(doc[:300])

    print("-" * 60)