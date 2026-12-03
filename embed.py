
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Sample sentences
sentences = [
    "How do I reset my password?",
    "I forgot my login credentials."
]

# Load pretrained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert sentences into vectors
embeddings = model.encode(sentences)

# Display embeddings
print("Embeddings:")
print(embeddings)

# Display vector dimensions
print("\nEmbedding shape:", embeddings.shape)

# Calculate cosine similarity
similarity = cosine_similarity(
    [embeddings[0]],
    [embeddings[1]]
)

print("\nCosine similarity:", similarity[0][0])
