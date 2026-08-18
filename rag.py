from sentence_transformers import SentenceTransformer
import chromadb

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("documents")

question = input("Question: ")

query_embedding = model.encode(question).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

print("\n========== RESULTS ==========\n")

for doc in results["documents"][0]:
    print(doc)
    print("\n--------------------\n")