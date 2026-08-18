import chromadb

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("documents_chunked")

results = collection.get(
    include=["documents", "metadatas"]
)

for doc, meta in zip(
    results["documents"],
    results["metadatas"]
):
    print("SOURCE:", meta["source"])
    print("CHUNK:", meta["chunk_id"])
    print("TEXT:", doc[:100])
    print("-" * 50)