import os

def load_documents(data_path="data"):
    documents = []
    for file in os.listdir(data_path):
        with open(os.path.join(data_path, file), "r", encoding="utf-8") as f:
            documents.append(f.read())
    return documents