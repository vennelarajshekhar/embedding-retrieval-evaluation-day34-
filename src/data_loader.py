import json


def load_documents():
    with open("data/documents.json", "r", encoding="utf-8") as file:
        documents = json.load(file)

    return documents
if __name__ == "__main__":
    documents = load_documents()

    for document in documents:
        print(document["title"])