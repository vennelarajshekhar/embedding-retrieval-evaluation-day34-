from sentence_transformers import SentenceTransformer
from data_loader import load_documents


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Load our documents
documents = load_documents()


# Extract the text/content from each document
texts = [document["content"] for document in documents]


# Generate embeddings for all documents
document_embeddings = model.encode(texts)


# Display information
print("Number of documents:", len(documents))
print("Embedding shape:", document_embeddings.shape)


# Display the first embedding
print("\nFirst document embedding:")
print(document_embeddings[0])


# Display the number of dimensions
print("\nDimensions of first embedding:")
print(len(document_embeddings[0]))