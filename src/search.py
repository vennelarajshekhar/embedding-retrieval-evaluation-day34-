from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from data_loader import load_documents


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Load documents
documents = load_documents()


# Extract document text
texts = [document["content"] for document in documents]


# Generate document embeddings
document_embeddings = model.encode(texts)


# User's question
query = "How can I change my password?"


# Generate embedding for the question
query_embedding = model.encode([query])


# Calculate cosine similarity
similarities = cosine_similarity(
    query_embedding,
    document_embeddings
)[0]


# Rank documents from highest similarity to lowest
ranked_indices = similarities.argsort()[::-1]


# Number of results we want
top_k = 3


print("\nTop", top_k, "most relevant documents:\n")


for rank, index in enumerate(ranked_indices[:top_k], start=1):
    print(
        rank,
        ".",
        documents[index]["title"],
        "->",
        similarities[index]
    )