import os

from dotenv import load_dotenv
from google import genai

from ingest import build_chunks
from retrieve import build_index, retrieve

load_dotenv()  # reads your key from the .env file

# If you get a "model not found" error, check AI Studio's docs for a current model name
MODEL_NAME = "gemini-3.5-flash"

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def build_prompt(question, results):
    context = "\n\n".join(
        f"[Page {r['page']}]\n{r['text']}" for r in results
    )
    return f"""You are a study assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I couldn't find that in the document."
Mention the page numbers you used, like (Page 24).

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def answer(question, index, chunks, k=4):
    results = retrieve(question, index, chunks, k=k)
    prompt = build_prompt(question, results)
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text, results


if __name__ == "__main__":
    chunks = build_chunks("sample.pdf")
    index = build_index(chunks)
    print(f"Ready. Indexed {len(chunks)} chunks.\n")

    while True:
        question = input("Ask a question (or type 'quit'): ")
        if question.strip().lower() == "quit":
            break
        text, results = answer(question, index, chunks)
        print("\n" + text)
        print("\nSources: pages", sorted({r["page"] for r in results}))
        print()