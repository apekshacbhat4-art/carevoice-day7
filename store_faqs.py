import json
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Load FAQ data
with open("data/faqs.json", "r") as file:
    faqs = json.load(file)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract questions
questions = [faq["question"] for faq in faqs]

# Convert questions into vectors
embeddings = model.encode(questions)

# Create Qdrant local database
client = QdrantClient(path="./qdrant_data")

# Create collection
client.create_collection(
    collection_name="carevoice_faqs",
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE
    )
)

# Store FAQ vectors
points = []

for i, faq in enumerate(faqs):
    points.append(
        PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={
                "faq_id": faq["id"],
                "question": faq["question"]
            }
        )
    )

client.upsert(
    collection_name="carevoice_faqs",
    points=points
)

print(f"Successfully embedded and stored {len(faqs)} FAQs!")
