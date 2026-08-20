from utils.chunker import chunk_text

text = """
Machine Learning is a branch of Artificial Intelligence.
It allows computers to learn from data.
Supervised learning uses labeled data.
Unsupervised learning finds patterns.
Deep learning uses neural networks.
"""

chunks = chunk_text(
    text,
    chunk_size=10,
    overlap=2
)

for i, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {i}")
    print(chunk)