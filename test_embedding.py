from utils.embeddings import create_embeddings


chunks = [
    "Machine Learning is a subset of Artificial Intelligence.",
    "Supervised learning uses labeled data.",
    "Deep Learning uses neural networks."
]


embeddings = create_embeddings(chunks)


print("Number of chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nFirst embedding:")
print(embeddings[0])