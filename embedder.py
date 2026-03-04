from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
# all-MiniLM-L6-v2 sentence transformer model
# to convert text chunks into 384-dimensional 
# dense vector embeddings

def create_embeddings(chunks):
    return model.encode(chunks)