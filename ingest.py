from pypdf import PdfReader


def load_pdf(path):
    """Read a PDF and return a list of pages with their text."""
    reader = PdfReader(path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"page": page_number, "text": text})
    return pages


def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks of roughly chunk_size words."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def build_chunks(path):
    """Return a list of chunks, each remembering which page it came from."""
    all_chunks = []
    for page in load_pdf(path):
        for chunk in chunk_text(page["text"]):
            all_chunks.append({"page": page["page"], "text": chunk})
    return all_chunks


if __name__ == "__main__":
    chunks = build_chunks("sample.pdf")
    print(f"Total chunks: {len(chunks)}\n")
    for c in chunks[:3]:
        print(f"--- Page {c['page']} ---")
        print(c["text"][:300])
        print()