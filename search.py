from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Load the same embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to our stored Qdrant database
client = QdrantClient(path="./qdrant_data")

while True:
    user_input = input("\nEnter your question (or type exit): ")

    if user_input.lower() == "exit":
        break

    # Convert user question into a vector
    query_vector = model.encode(user_input).tolist()

    # Search for the top 3 matching FAQs
    results = client.query_points(
        collection_name="carevoice_faqs",
        query=query_vector,
        limit=3
    ).points

    print("\nTop 3 matching FAQs:")

    for result in results:
        print(f"\nFAQ ID: {result.payload['faq_id']}")
        print(f"Question: {result.payload['question']}")
        print(f"Similarity: {result.score:.3f}")

client.close()
