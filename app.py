import streamlit as st

import query
import ingest
import config


st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)


# Store chat messages while the app is running
if "messages" not in st.session_state:
    st.session_state.messages = []


st.sidebar.title("📄 PDF Settings")


# Check whether the FAISS index is available
if config.FAISS_INDEX.exists():
    st.sidebar.success("✅ Vector Database Ready")
else:
    st.sidebar.warning("⚠️ No Vector Database")


uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF",
    type="pdf"
)


if uploaded_file is not None:

    st.sidebar.info(
        f"Current PDF: {uploaded_file.name}"
    )

    if st.sidebar.button("⚡ Process PDF"):

        # Create the data folder if it doesn't exist
        config.DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Remove previously uploaded PDFs
        for pdf in config.DATA_DIR.glob("*.pdf"):
            pdf.unlink()

        # Save the uploaded PDF
        save_path = config.DATA_DIR / uploaded_file.name

        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Create the FAISS index
        with st.spinner("Processing PDF..."):
            try:
                ingest.main()

                st.sidebar.success(
                    "✅ PDF processed successfully!"
                )

                st.rerun()

            except Exception as e:
                st.sidebar.error(
                    f"Failed to process PDF: {e}"
                )

else:
    st.sidebar.info("No PDF uploaded")


# Clear chat
if st.sidebar.button("🗑 Clear Chat"):

    st.session_state.messages = []

    st.rerun()


# Main page
st.title("🤖 PDF RAG Chatbot")

st.caption(
    "Upload a PDF and ask questions about its content."
)

st.divider()


question = st.text_input(
    "Ask a question",
    placeholder="Example: What are the different normal forms?"
)


if st.button(
    "🔍 Ask Question",
    use_container_width=True
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    elif not config.FAISS_INDEX.exists():

        st.warning(
            "Please upload and process a PDF first."
        )

    else:

        with st.spinner("Searching the PDF..."):

            try:

                # Keep previous questions and answers
                history = ""

                for message in st.session_state.messages:

                    history += (
                        f"Question: {message['question']}\n"
                        f"Answer: {message['answer']}\n\n"
                    )

                # Ask the RAG system
                answer, context, sources = query.ask_question(
                    question,
                    history
                )

                # Save the conversation
                st.session_state.messages.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                    "context": context
                })

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )


# Display chat history
if st.session_state.messages:

    st.divider()

    st.subheader("💬 Chat History")

    for message in st.session_state.messages:

        st.markdown("### 🙋 You")

        st.write(
            message["question"]
        )

        st.markdown("### 🤖 Bot")

        st.write(
            message["answer"]
        )

        # Show source pages
        if message["sources"]:

            with st.expander("📚 Sources"):

                for page in message["sources"]:

                    st.write(
                        f"📄 Page {page}"
                    )

        # Show retrieved chunks
        with st.expander("📄 Retrieved Context"):

            st.write(
                message["context"]
            )