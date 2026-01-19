from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
embedding = OllamaEmbeddings(model="bge-m3:latest")
PERSIST_DIR = "./vector_stores/autodrive_kb"

def build_chroma(documents):
    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embedding,
        persist_directory=PERSIST_DIR
    )
    return vectordb

def load_chroma():
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding
    )