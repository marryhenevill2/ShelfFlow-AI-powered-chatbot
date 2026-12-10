
import streamlit as st
from rag_pipeline import ask_question

# Page configuration
st.set_page_config(
    page_title="ShelfFlow AI Assistant",
    page_icon="📦",
    layout="centered"
)

# Application heading
st.title("📦 ShelfFlow AI Assistant")

st.caption(
    "Your intelligent assistant for ShelfFlow inventory "
    "and customer-order management."
)

st.markdown("---")

# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 I'm the ShelfFlow AI Assistant. "
                "Ask me anything about ShelfFlow's features, "
                "inventory management, products, or order workflows."
            )
        }
    ]

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📚 View source documents"):
                for source in message["sources"]:
                    st.write(source.replace("\\", "/").split("/")[-1])

# User chat input
question = st.chat_input("Ask a question about ShelfFlow...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching ShelfFlow knowledge base..."):
            try:
                result = ask_question(question)

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:
                    with st.expander("📚 View source documents"):
                        for source in sources:
                            st.write(
                                source.replace("\\", "/").split("/")[-1]
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }
                )

            except Exception as error:
                st.error(
                    "Something went wrong. Please try again."
                )
                print(f"Chatbot error: {error}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": "Sorry, I couldn't process your question."
                    }
                )

# Sidebar
with st.sidebar:
    st.header("📦 About ShelfFlow AI")

    st.write(
        "An AI-powered product assistant using "
        "Retrieval-Augmented Generation (RAG) to answer "
        "questions from ShelfFlow documentation."
    )

    st.markdown("---")
    st.subheader("Technology Stack")

    st.write("🐍 Python")
    st.write("🦜 LangChain")
    st.write("🗄️ ChromaDB")
    st.write("🤗 Hugging Face")
    st.write("⚡ Groq LLM")
    st.write("🎈 Streamlit")

    st.markdown("---")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()