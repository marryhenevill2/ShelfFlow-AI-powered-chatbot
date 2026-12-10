
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Check your .env file."
    )

# Load the same embedding model used during ingestion
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to the existing ChromaDB collection
vector_store = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings,
    collection_name="shelfflow_knowledge"
)

# Configure the retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# Configure Groq language model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=GROQ_API_KEY
)


def ask_question(question):
    """Retrieve relevant information and generate an answer."""

    if not question or not question.strip():
        return {
            "answer": "Please enter a question.",
            "sources": []
        }

    # Retrieve relevant document chunks
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return {
            "answer": (
                "I couldn't find relevant information "
                "in the ShelfFlow documentation."
            ),
            "sources": []
        }

    # Combine retrieved content
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Build the LLM prompt
    prompt = f"""
You are ShelfFlow's product-support assistant.

Answer the user's question using ONLY the supplied context.

Instructions:
1. Give clear, accurate and helpful answers.
2. Do not invent product features or policies.
3. If the context does not contain the answer, say:
   "I couldn't find that information in the ShelfFlow documentation."
4. Explain technical concepts in simple language.
5. Use numbered steps when explaining procedures.

DOCUMENTATION CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    # Generate response
    response = llm.invoke(prompt)

    # Collect source documents
    sources = list(dict.fromkeys(
        doc.metadata.get("source", "Unknown source")
        for doc in retrieved_docs
    ))

    return {
        "answer": response.content,
        "sources": sources
    }
