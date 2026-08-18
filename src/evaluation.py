import json

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import load_documents


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Load documents
documents = load_documents()


# Extract document text
texts = [document["content"] for document in documents]


# Generate document embeddings
document_embeddings = model.encode(texts)


# Load evaluation questions
with open(
    "data/evaluation_questions.json",
    "r",
    encoding="utf-8"
) as file:
    evaluation_questions = json.load(file)


# Counters
top_1_correct = 0
top_3_correct = 0


# Test every question
for item in evaluation_questions:

    question = item["question"]
    expected_document = item["expected_document"]

    # Convert question into embedding
    query_embedding = model.encode([question])

    # Calculate similarity
    similarities = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Rank documents
    ranked_indices = similarities.argsort()[::-1]

    # Get Top 1
    top_1_document = documents[ranked_indices[0]]["title"]

    # Get Top 3
    top_3_documents = [
        documents[index]["title"]
        for index in ranked_indices[:3]
    ]

    # Check Top 1
    top_1_match = top_1_document == expected_document

    # Check Top 3
    top_3_match = expected_document in top_3_documents

    if top_1_match:
        top_1_correct += 1

    if top_3_match:
        top_3_correct += 1

    print("\nQuestion:", question)
    print("Expected:", expected_document)
    print("Top 1:", top_1_document)
    print("Top 3:", top_3_documents)
    print("Top 1 Correct:", top_1_match)
    print("Top 3 Correct:", top_3_match)


# Calculate evaluation scores
total_questions = len(evaluation_questions)

top_1_accuracy = top_1_correct / total_questions
top_3_accuracy = top_3_correct / total_questions


print("\n==============================")
print("RETRIEVAL EVALUATION")
print("==============================")

print(
    "Top-1 Accuracy:",
    round(top_1_accuracy * 100, 2),
    "%"
)

print(
    "Top-3 Accuracy:",
    round(top_3_accuracy * 100, 2),
    "%"
)