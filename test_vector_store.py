from utils.embeddings import create_embeddings
from utils.vector_store import add_documents


# Sample chunks
chunks = [
    "Machine Learning is a subset of Artificial Intelligence.",
    "Supervised learning uses labeled data.",
    "Deep Learning uses neural networks."
]


# Create embeddings
embeddings = create_embeddings(chunks)


# Store in ChromaDB
count = add_documents(
    chunks,
    embeddings
)


print(f"Successfully stored {count} chunks in ChromaDB.")