from sentence_transformers import SentenceTransformer

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

text = "Kubernetes is a container orchestration platform."

embedding = model.encode(text)

print("Embedding length:", len(embedding))
print("First 10 values:")
print(embedding[:10])