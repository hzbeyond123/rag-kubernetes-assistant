from sentence_transformers import CrossEncoder

print("Loading reranker...")

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

question = "How do I troubleshoot a crashed Kubernetes container?"

documents = [
    "Amazon S3 is an object storage service.",
    "Use kubectl logs to troubleshoot a crashed container.",
    "Kubernetes Pods can enter CrashLoopBackOff when a container repeatedly crashes."
]

pairs = [
    [question, document]
    for document in documents
]

scores = model.predict(pairs)

for document, score in zip(documents, scores):
    print("\nScore:", score)
    print("Document:", document)