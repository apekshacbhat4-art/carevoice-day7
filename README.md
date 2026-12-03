# CareVoice - Semantic FAQ Search

## Overview
A semantic search system that retrieves the top 3 most relevant FAQs based on a user's question using sentence embeddings and vector similarity.

## Technologies Used
- Python
- Sentence Transformers
- all-MiniLM-L6-v2
- Qdrant
- Cosine Similarity

## How It Works
1. Load 50 predefined healthcare FAQs.
2. Convert FAQ questions into 384-dimensional embeddings.
3. Store embeddings in a Qdrant vector database.
4. Convert user queries into embeddings using the same model.
5. Retrieve the top 3 most similar FAQs using vector search.
6. Evaluate retrieval performance using hit-rate@3.

## Project Structure
- data/faqs.json - 50 predefined FAQs
- embed.py - Initial embedding experiment
- store_faqs.py - Embeds and stores FAQs in Qdrant
- search.py - Interactive semantic search
- test_queries.json - 10 evaluation queries
- evaluate.py - Evaluates retrieval performance
- results.json - Evaluation results

## Evaluation

Hit-rate@3: 9/10 = 90%

9 out of 10 expected FAQs were retrieved within the top 3 results.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
