import os

from dotenv import load_dotenv
from google import genai

from ingest import build_chunks
from retrieve import build_index, retrieve

load_dotenv() 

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


def rewrite_question(question, history):
    """Turn a follow-up like 'give an example of that' into a standalone question."""
    if not history:
        return question

    recent = history[-4:]
    convo = "\n".join(
        f"{m['role'].capitalize()}: {m['content'][:300]}" for m in recent
    )
    prompt = f"""Below is a conversation about a document. Rewrite the FINAL QUESTION as a fully standalone question.
- Replace words like "it", "that", "this", "they" with the specific topic they refer to.
- If "that" is unclear, pick the main topic of the last Assistant message.
- Keep it short and keep key terms from the conversation.
- If the question is already standalone, return it unchanged.
Return only the rewritten question, nothing else.

CONVERSATION:
{convo}

FINAL QUESTION: {question}

STANDALONE QUESTION:"""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text.strip()


def answer(question, index, chunks, history=None, k=4):
    standalone = rewrite_question(question, history)
    print(f"[Rewritten question] {standalone}")  # shows in the terminal
    results = retrieve(standalone, index, chunks, k=k)
    prompt = build_prompt(standalone, results)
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