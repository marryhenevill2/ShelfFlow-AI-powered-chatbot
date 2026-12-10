
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Load Word documents
product_loader = DirectoryLoader(
    str(DATA_DIR / "product_docs"),
    glob="**/*.docx",
    loader_cls=Docx2txtLoader
)

faq_loader = DirectoryLoader(
    str(DATA_DIR / "faq"),
    glob="**/*.docx",
    loader_cls=Docx2txtLoader
)

documents = product_loader.load() + faq_loader.load()

print(f"Loaded {len(documents)} documents.")

# Split documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} text chunks.")

# Generate embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Save chunks in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=str(CHROMA_DIR),
    collection_name="shelfflow_knowledge"
)

print("Documents successfully stored in ChromaDB!")
