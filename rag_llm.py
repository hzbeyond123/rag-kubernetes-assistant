from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
import ollama


# ==========================
# 1. Load Models
# ==========================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Loading reranker...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ==========================
# 2. Connect to ChromaDB
# ==========================

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    "documents_pdf"
)


# ==========================
# 3. Configuration
# ==========================

DISTANCE_THRESHOLD = 0.7

INITIAL_TOP_K = 10

FINAL_TOP_K = 3


# ==========================
# 4. Question Loop
# ==========================

while True:

    question = input(
        "\nQuestion (or 'quit'): "
    )

    if question.lower() == "quit":
        break


    # ==========================
    # 5. Query Embedding
    # ==========================

    query_embedding = embedding_model.encode(
        question
    ).tolist()


    # ==========================
    # 6. Vector Search
    # ==========================

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=INITIAL_TOP_K,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )


    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    distances = results["distances"][0]


    # ==========================
    # 7. Display Vector Search
    # ==========================

    print(
        "\n========== VECTOR SEARCH ==========\n"
    )

    for meta, distance in zip(
        metadatas,
        distances
    ):

        source = meta.get(
            "source",
            "unknown"
        )

        chunk_id = meta.get(
            "chunk_id",
            "unknown"
        )

        page = meta.get(
            "page"
        )

        if page is not None:

            location = (
                f"Page {page} | "
                f"Chunk {chunk_id}"
            )

        else:

            location = (
                f"Chunk {chunk_id}"
            )

        print(
            f"{source} | "
            f"{location} | "
            f"Distance: {distance:.4f}"
        )


    # ==========================
    # 8. Distance Filtering
    # ==========================

    filtered = []

    for doc, meta, distance in zip(
        documents,
        metadatas,
        distances
    ):

        if distance <= DISTANCE_THRESHOLD:

            filtered.append(
                (doc, meta, distance)
            )


    print(
        f"\nRetrieved: {len(documents)}"
    )

    print(
        f"After filtering: {len(filtered)}"
    )


    if not filtered:

        print(
            "\nI don't have enough information "
            "in the provided documents."
        )

        continue


    # ==========================
    # 9. Prepare Reranker Input
    # ==========================

    rerank_pairs = [
        [question, item[0]]
        for item in filtered
    ]


    # ==========================
    # 10. Reranking
    # ==========================

    rerank_scores = reranker.predict(
        rerank_pairs
    )


    reranked = []

    for item, score in zip(
        filtered,
        rerank_scores
    ):

        doc = item[0]

        meta = item[1]

        distance = item[2]

        reranked.append(
            (
                doc,
                meta,
                distance,
                float(score)
            )
        )


    # Highest reranker score first

    reranked.sort(
        key=lambda x: x[3],
        reverse=True
    )


    # ==========================
    # 11. Select Final Top K
    # ==========================

    final_results = reranked[
        :FINAL_TOP_K
    ]


    # ==========================
    # 12. Display Reranking
    # ==========================

    print(
        "\n========== RERANKING ==========\n"
    )

    for doc, meta, distance, score in final_results:

        print(
            f"SOURCE: {meta['source']}"
        )

        if meta.get("page") is not None:

            print(
                f"PAGE: {meta['page']}"
            )

        print(
            f"CHUNK: {meta['chunk_id']}"
        )

        print(
            f"Vector Distance: {distance:.4f}"
        )

        print(
            f"Reranker Score: {score:.4f}"
        )

        print(
            "-" * 50
        )


    # ==========================
    # 13. Build Context
    # ==========================

    context_parts = []

    for doc, meta, distance, score in final_results:

        source = meta.get(
            "source",
            "unknown"
        )

        page = meta.get(
            "page"
        )

        chunk_id = meta.get(
            "chunk_id",
            "unknown"
        )

        if page is not None:

            location = (
                f"Page: {page}\n"
                f"Chunk: {chunk_id}"
            )

        else:

            location = (
                f"Chunk: {chunk_id}"
            )

        context_parts.append(
            f"""
SOURCE: {source}
{location}

CONTENT:
{doc}
"""
        )


    context = "\n\n".join(
        context_parts
    )


    # ==========================
    # 14. Build Prompt
    # ==========================

    prompt = f"""
You are a technical knowledge assistant.

Answer the user's question using ONLY the
information provided in the context.

If the answer cannot be found in the context,
say:

"I don't have enough information in the provided documents."

Do not use outside knowledge.

Context:

{context}

Question:

{question}

Answer:
"""


    # ==========================
    # 15. Call Llama
    # ==========================

    print(
        "\n========== GENERATING ANSWER ==========\n"
    )

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )


    # ==========================
    # 16. Display Answer
    # ==========================

    print(
        "\n========================================"
    )

    print("ANSWER")

    print(
        "========================================\n"
    )

    print(
        response["message"]["content"]
    )


    # ==========================
    # 17. Display Sources
    # ==========================

    print(
        "\n========================================"
    )

    print("SOURCES")

    print(
        "========================================\n"
    )

    for doc, meta, distance, score in final_results:

        source = meta.get(
            "source",
            "unknown"
        )

        chunk_id = meta.get(
            "chunk_id",
            "unknown"
        )

        page = meta.get(
            "page"
        )

        if page is not None:

            print(
                f"- {source} | "
                f"Page {page} | "
                f"Chunk {chunk_id} | "
                f"Reranker Score: {score:.4f}"
            )

        else:

            print(
                f"- {source} | "
                f"Chunk {chunk_id} | "
                f"Reranker Score: {score:.4f}"
            )