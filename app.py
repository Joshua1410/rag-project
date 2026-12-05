import streamlit as st

from ingest import build_chunks
from retrieve import build_index
from answer import answer

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

# ---------- Sidebar: upload ----------
uploaded = st.sidebar.file_uploader("Upload a PDF", type="pdf")

if uploaded is None:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

# Only re-index when a new file is uploaded
if st.session_state.get("file_name") != uploaded.name:
    with st.spinner("Reading and indexing your PDF..."):
        chunks = build_chunks(uploaded)
        if not chunks:
            st.error("No text found. This PDF may be a scanned image.")
            st.stop()
        st.session_state.chunks = chunks
        st.session_state.index = build_index(chunks)
        st.session_state.file_name = uploaded.name
        st.session_state.messages = []  # reset chat for the new file

st.sidebar.success(f"Indexed {len(st.session_state.chunks)} chunks")

# ---------- Show past messages ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**Page {s['page']}**")
                    st.write(s["text"][:400] + "...")

# ---------- Chat input ----------
question = st.chat_input("Ask a question about your PDF")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                text, results = answer(
                    question, st.session_state.index, st.session_state.chunks, history=st.session_state.messages[:-1],
                )
            except Exception as e:
                text, results = f"Something went wrong: {e}", []
        st.markdown(text)
        if results:
            with st.expander("Sources"):
                for s in results:
                    st.markdown(f"**Page {s['page']}**")
                    st.write(s["text"][:400] + "...")

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": results}
    )