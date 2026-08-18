import json

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import load_documents


# Models we want to compare
models = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2"
]


# Load documents
documents = load_documents()

texts = [document["content"] for document in documents]


# Load evaluation questions
with open(
    "data/evaluation_questions.json",
    "r",
    encoding="utf-8"
) as file:
    evaluation_questions = json.load(file)


# Compare each model
for model_name in models:

    print("\n================================")
    print("MODEL:", model_name)
    print("================================")

    # Load model
    model = SentenceTransformer(model_name)

    # Generate document embeddings
    document_embeddings = model.encode(texts)

    top_1_correct = 0
    top_3_correct = 0

    # Test every question
    for item in evaluation_questions:

        question = item["question"]
        expected_document = item["expected_document"]

        # Generate query embedding
        query_embedding = model.encode([question])

        # Calculate similarity
        similarities = cosine_similarity(
            query_embedding,
            document_embeddings
        )[0]

        # Rank documents
        ranked_indices = similarities.argsort()[::-1]

        # Top 1
        top_1_document = documents[ranked_indices[0]]["title"]

        # Top 3
        top_3_documents = [
            documents[index]["title"]
            for index in ranked_indices[:3]
        ]

        # Check results
        if top_1_document == expected_document:
            top_1_correct += 1

        if expected_document in top_3_documents:
            top_3_correct += 1

    # Calculate accuracy
    total_questions = len(evaluation_questions)

    top_1_accuracy = (
        top_1_correct / total_questions
    ) * 100

    top_3_accuracy = (
        top_3_correct / total_questions
    ) * 100

    print(
        "Top-1 Accuracy:",
        round(top_1_accuracy, 2),
        "%"
    )

    print(
        "Top-3 Accuracy:",
        round(top_3_accuracy, 2),
        "%"
    )