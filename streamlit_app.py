import streamlit as st

from llama_index.core import load_index_from_storage
from llama_index.core import StorageContext

from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from groq import Groq

import faiss

# =========================
# PAGE TITLE
# =========================

st.title("📘 Context-Aware FAQ Bot")

# =========================
# GROQ API KEY
# =========================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# =========================
# LOAD EMBEDDING MODEL
# =========================

embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# LOAD FAISS INDEX
# =========================

faiss_index = faiss.read_index(
    "./storage/default__vector_store.json"
)

vector_store = FaissVectorStore(
    faiss_index=faiss_index
)

# =========================
# STORAGE CONTEXT
# =========================

storage_context = StorageContext.from_defaults(
    vector_store=vector_store,
    persist_dir="./storage"
)

# =========================
# LOAD INDEX
# =========================

index = load_index_from_storage(
    storage_context=storage_context,
    embed_model=embed_model
)

# =========================
# RETRIEVER
# =========================

retriever = index.as_retriever(
    similarity_top_k=3
)

# =========================
# GROQ CLIENT
# =========================

client = Groq(
    api_key=GROQ_API_KEY
)

# =========================
# USER INPUT
# =========================

query = st.text_input(
    "Ask your question"
)

# =========================
# BUTTON
# =========================

if st.button("Submit"):

    # Retrieve chunks
    nodes = retriever.retrieve(query)

    context = "\n\n".join(
        [node.text for node in nodes]
    )

    # Prompt
    prompt = f"""
You are a helpful FAQ assistant.

Answer ONLY from the provided context.

If answer is not available in context,
say:
"I could not find relevant information."

Context:
{context}

Question:
{query}

Answer:
"""

    # Generate answer
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    # Final answer
    answer = response.choices[0].message.content

    # Display answer
    st.subheader("Answer")
    st.write(answer)