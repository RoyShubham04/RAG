"""Document ingestion for Hybrid RAG."""

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.retrievers import BM25Retriever

from .config import PDF_PATH, VECTOR_DB_PATH, CHUNK_SIZE, CHUNK_OVERLAP
from API_set import API_KEYS


def load_pdf(pdf_path: Path = PDF_PATH):
    """Load PDF and return pages."""
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    print(f"Loaded {len(docs)} PDF pages.")
    return docs


def split_documents(docs, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Split documents into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    return chunks


def create_vector_store(chunks, embedding_model, persist_dir: Path = VECTOR_DB_PATH):
    """Create or load Chroma vector store."""
    vectorstore = Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embedding_model
    )

    if vectorstore._collection.count() == 0:
        print("Creating new vector database...")
        vectorstore.add_documents(chunks)
        print("Embeddings successfully stored!")
    else:
        print("Existing vector database found.")
        print("Skipping embedding generation.")

    print(f"Total stored chunks: {vectorstore._collection.count()}")
    return vectorstore


def get_retrievers(chunks, vectorstore, top_k: int = 5):
    """Create vector and BM25 retrievers."""
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    print("Vector retriever created.")

    bm25_retriever = BM25Retriever.from_documents(chunks, k=top_k)
    print("BM25 retriever created.")

    return vector_retriever, bm25_retriever


def initialize_ingestion_pipeline(pdf_path: Path = PDF_PATH):
    """Run full ingestion pipeline."""
    print("\nInitializing RAG components...")

    # Load and split
    docs = load_pdf(pdf_path)
    chunks = split_documents(docs)

    # Create embeddings and vector store
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        api_key=API_KEYS[0]
    )
    vectorstore = create_vector_store(chunks, embedding_model)

    # Create retrievers
    vector_retriever, bm25_retriever = get_retrievers(chunks, vectorstore)

    return vector_retriever, bm25_retriever, chunks