from llama_index.core import VectorStoreIndex
from llama_index.core import SimpleDirectoryReader
from llama_index.core import StorageContext

from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

import faiss

# Load documents
documents = SimpleDirectoryReader("data").load_data()

# Embedding model
embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS index
faiss_index = faiss.IndexFlatL2(384)

# Create vector store
vector_store = FaissVectorStore(
    faiss_index=faiss_index
)

# Storage context
storage_context = StorageContext.from_defaults(
    vector_store=vector_store
)

# Create index
index = VectorStoreIndex.from_documents(
    documents,
    embed_model=embed_model,
    storage_context=storage_context
)

# Save index
index.storage_context.persist("./storage")

print("Documents indexed successfully!")