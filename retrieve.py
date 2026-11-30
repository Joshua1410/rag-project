import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import build_chunks

# This model downloads automatically the first time (about 90 MB)
model = SentenceTransformer("all-MiniLM-L6-v2")


def build_index(chunks):
    """Turn every chunk into numbers and store them in a FAISS index."""
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve(question, index, chunks, k=4):
    """Return the k chunks most similar in meaning to the question."""
    q_embedding = model.encode([question], normalize_embeddings=True)
    q_embedding = np.array(q_embedding, dtype="float32")

    scores, ids = index.search(q_embedding, k)

    results = []
    for score, i in zip(scores[0], ids[0]):
        results.append({
            "page": chunks[i]["page"],
            "text": chunks[i]["text"],
            "score": float(score),
        })
    return results


if __name__ == "__main__":
    chunks = build_chunks("sample.pdf")
    index = build_index(chunks)
    print(f"Indexed {len(chunks)} chunks.\n")

    while True:
        question = input("Ask a question (or type 'quit'): ")
        if question.strip().lower() == "quit":
            break
        for r in retrieve(question, index, chunks):
            print(f"\n--- Page {r['page']} (score {r['score']:.2f}) ---")
            print(r["text"][:300])
        print()