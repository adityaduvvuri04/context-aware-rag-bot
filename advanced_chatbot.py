import streamlit as st
import os
from dotenv import load_dotenv

from groq import Groq

from llama_index.core import (
    load_index_from_storage,
    StorageContext
)

from llama_index.vector_stores.faiss import FaissVectorStore

from llama_index.embeddings.huggingface import (
    HuggingFaceEmbedding
)

import faiss

# =====================================
# LOAD ENV VARIABLES
# =====================================

load_dotenv()

# =====================================
# PAGE TITLE
# =====================================

st.title("🤖 Agentic Context-Aware FAQ Bot")

# =====================================
# GROQ API KEY
# =====================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = Groq(api_key=GROQ_API_KEY)

# =====================================
# LOAD EMBEDDING MODEL
# =====================================

embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================
# LOAD FAISS INDEX
# =====================================

faiss_index = faiss.read_index(
    "./storage/default__vector_store.json"
)

vector_store = FaissVectorStore(
    faiss_index=faiss_index
)

# =====================================
# STORAGE CONTEXT
# =====================================

storage_context = StorageContext.from_defaults(
    vector_store=vector_store,
    persist_dir="./storage"
)

# =====================================
# LOAD INDEX
# =====================================

index = load_index_from_storage(
    storage_context=storage_context,
    embed_model=embed_model
)

# =====================================
# RETRIEVER AGENT
# =====================================

retriever = index.as_retriever(
    similarity_top_k=3
)

# =====================================
# USER INPUT
# =====================================

query = st.text_input(
    "Ask Question"
)

# =====================================
# BUTTON
# =====================================

if st.button("Generate Answer"):

    # =====================================
    # RETRIEVER AGENT
    # =====================================

    nodes = retriever.retrieve(query)

    context = "\n\n".join(
        [node.text for node in nodes]
    )

    st.subheader("📄 Retrieved Context")

    st.write(context)

    # =====================================
    # GENERATOR AGENT
    # =====================================

    generation_prompt = f"""
You are a helpful FAQ assistant.

Answer ONLY from the provided context.

If answer is not available,
say:
'I could not find relevant information.'

Context:
{context}

Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": generation_prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    st.subheader("🤖 Generated Answer")

    st.write(answer)

    # =====================================
    # EVALUATION AGENT
    # =====================================

    evaluation_prompt = f"""
You are an AI Evaluation Agent.

Evaluate the answer ONLY using the context.

Question:
{query}

Context:
{context}

Answer:
{answer}

Evaluate:
1. Accuracy (0-10)
2. Completeness (0-10)
3. Integrity (0-10)
4. Relevance (0-10)
5. Hallucination Risk (Low/Medium/High)
6. Final Score (0-10)
7. Feedback

Return structured format.
"""

    evaluation_response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": evaluation_prompt
            }
        ]
    )

    evaluation = evaluation_response.choices[0].message.content

    st.subheader("📊 Evaluation Agent Output")

    st.write(evaluation)

    # =====================================
    # REWRITER AGENT
    # =====================================

    rewrite_prompt = f"""
You are a Rewriter Agent.

Improve the answer using evaluation feedback.

Question:
{query}

Context:
{context}

Original Answer:
{answer}

Evaluation Feedback:
{evaluation}

Generate improved answer.
"""

    rewrite_response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": rewrite_prompt
            }
        ]
    )

    improved_answer = (
        rewrite_response
        .choices[0]
        .message
        .content
    )

    st.subheader("✨ Improved Final Answer")

    st.write(improved_answer)