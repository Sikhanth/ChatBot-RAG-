import os
from loader import load_documents
from chunker import chunk_text
from embedder import create_embeddings
from vector_store import VectorStore
from retriever import retrieve
from generator import generate_answer


def main():
    print("🚀 Starting RAG System...\n")

    # Fix path to data folder 
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data")

    # Load documents
    documents = load_documents(data_path)
    
    if not documents:
        print("❌ No documents found in data folder.")
        return

    print(f" Loaded {len(documents)} documents.")

    # Chunk documents
    all_chunks = []
    for doc in documents:
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)

    print(f" Created {len(all_chunks)} chunks.")

    # Create embeddings
    embeddings = create_embeddings(all_chunks)
    print(" Embeddings created.")

    # Create vector store
    vector_store = VectorStore(dimension=384)
    vector_store.add(embeddings, all_chunks)
    print(" Vector store ready.")

    # Ask user question
    question = input("\n💬 Ask a question: ")

    if not question.strip():
        print("❌ Empty question. Exiting.")
        return

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(question, vector_store)
    context = "\n".join(retrieved_chunks)

    # Generate answer
    answer = generate_answer(context, question)

    print("\n📌 Answer:\n")
    print(answer)


if __name__ == "__main__":
    main()