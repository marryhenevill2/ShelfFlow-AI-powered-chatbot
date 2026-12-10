
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from ingest import ingest_documents

# Load environment variables
load_dotenv()

# Project configuration
BASE_DIR = Path(__file__).resolve().parent

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Check your Streamlit Secrets."
    )


# Initialise knowledge base automatically
print("Checking ShelfFlow knowledge base...")

vector_store = ingest_documents()

# Configure retriever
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

    try:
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

        # Build prompt
        prompt = f"""
You are ShelfFlow's product-support assistant.

Answer the user's question using ONLY the supplied documentation.

Instructions:
1. Give clear, accurate and helpful answers.
2. Do not invent product features or policies.
3. If the documentation does not contain the answer,
   say you couldn't find that information.
4. Explain technical concepts in simple language.
5. Use numbered steps for procedures.
6. Keep answers relevant to ShelfFlow.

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

    except Exception as e:
        print(f"Chatbot error: {e}")

        return {
            "answer": (
                "Sorry, something went wrong while processing "
                "your question. Please try again."
            ),
            "sources": []
        }
