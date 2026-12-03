import json
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Load test questions
with open("test_queries.json", "r") as file:
    test_queries = json.load(file)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to Qdrant
client = QdrantClient(path="./qdrant_data")

results_data = []
hits = 0

for test in test_queries:

    query = test["query"]
    expected_id = test["expected_id"]

    # Convert input into vector
    query_vector = model.encode(query).tolist()

    # Retrieve top 3 FAQs
    results = client.query_points(
        collection_name="carevoice_faqs",
        query=query_vector,
        limit=3
    ).points

    retrieved_ids = []

    print("\nUser question:", query)
    print("Expected FAQ:", expected_id)
    print("\nTop 3 matches:")

    for result in results:
        faq_id = result.payload["faq_id"]
        retrieved_ids.append(faq_id)

        print(
            f"{faq_id} | "
            f"{result.payload['question']} | "
            f"Score: {result.score:.3f}"
        )

    # Check whether expected FAQ is in top 3
    hit = expected_id in retrieved_ids

    if hit:
        hits += 1

    results_data.append({
        "query": query,
        "expected_id": expected_id,
        "retrieved_ids": retrieved_ids,
        "hit": hit
    })

# Calculate hit-rate@3
hit_rate = hits / len(test_queries)

print("\n----------------------------")
print(f"Hit-rate@3: {hits}/{len(test_queries)}")
print(f"Hit-rate@3 percentage: {hit_rate * 100:.1f}%")
print("----------------------------")

# Save results
with open("results.json", "w") as file:
    json.dump(results_data, file, indent=4)

print("\nResults saved to results.json")

client.close()
