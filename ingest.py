
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "shelfflow_knowledge"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def ingest_documents():
    """Load ShelfFlow documents and initialise ChromaDB."""

    # Initialise embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Connect to existing ChromaDB collection
    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    # Check whether documents already exist
    existing_count = vector_store._collection.count()

    if existing_count > 0:
        print(
            f"Knowledge base already contains "
            f"{existing_count} chunks."
        )
        return vector_store

    print("Initialising ShelfFlow knowledge base...")

    # Load product documentation
    product_loader = DirectoryLoader(
        str(DATA_DIR / "product_docs"),
        glob="**/*.docx",
        loader_cls=Docx2txtLoader
    )

    # Load FAQ documentation
    faq_loader = DirectoryLoader(
        str(DATA_DIR / "faq"),
        glob="**/*.docx",
        loader_cls=Docx2txtLoader
    )

    documents = (
        product_loader.load() +
        faq_loader.load()
    )

    if not documents:
        raise ValueError(
            "No Word documents found. Check the data folders."
        )

    print(f"Loaded {len(documents)} documents.")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    if not chunks:
        raise ValueError("Document splitting produced no chunks.")

    # Store documents in ChromaDB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION_NAME
    )

    print(
        f"Successfully stored "
        f"{len(chunks)} chunks in ChromaDB."
    )

    return vector_store


if __name__ == "__main__":
    ingest_documents()
