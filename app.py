import streamlit as st
from utils.faiss_store import create_faiss_store
from utils.gemini_bot import create_model, get_response
from utils.prompt import WELCOME_MESSAGE, EXIT_MESSAGE
import atexit
import os

def cleanup_temp_pdfs():
    temp_pdf_dir = './temp_pdf/'
    if os.path.exists(temp_pdf_dir):
        for filename in os.listdir(temp_pdf_dir):
            file_path = os.path.join(temp_pdf_dir, filename)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
            except Exception as e:
                print(f"Error deleting file {file_path}: {e}")

atexit.register(cleanup_temp_pdfs)

st.title("RAG Company Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Rag Bot Settings")
    gemini_key = st.text_input("Enter your Gemini API Key", type="password")

    pdf_file = st.file_uploader("Upload your pdf for fetching", type=["pdf"], accept_multiple_files=False)
    pdf_chunk_size = st.number_input("PDF Chunk Size", min_value=100, max_value=2000, value=500, step=100)
    pdf_chunk_overlap = st.number_input("PDF Chunk Overlap", min_value=0, max_value=500, value=100, step=50)
    
    pdf_embedding_models_list = {
        "sentence-transformers/all-MiniLM-L6-v2": "MiniLM L6 v2",
        "sentence-transformers/all-mpnet-base-v2": "MPNet Base v2",
        "sentence-transformers/paraphrase-MiniLM-L3-v2": "Paraphrase MiniLM L3 v2"
    }

    llm_models_list = {
        "gemini-2.5-flash": "Gemini 2.5 Flash",
        "gemini-2.5-pro": "Gemini 2.5 Pro"
    }

    pdf_embedding_model = st.selectbox(
        "Select PDF Embedding Model",
        options=list(pdf_embedding_models_list.keys()),
        format_func=lambda x: pdf_embedding_models_list[x]
    )

    llm_model = st.selectbox(
        "Select LLM Model",
        options=list(llm_models_list.keys()),
        format_func=lambda x: llm_models_list[x]
    )


    start_bot = st.button("Start Bot")

    if start_bot:
        if not gemini_key or not pdf_file:
            st.error("Please provide all the required inputs.")
        else:
            with st.spinner("Creating FAISS store..."):
                # Downloading PDf file from Uploaded file
                location = './temp_pdf/' + pdf_file.name
                with open(location, "wb") as f:
                    f.write(pdf_file.getbuffer())

                st.session_state.gemini_key = gemini_key
                try:
                    faiss_store = create_faiss_store(
                        pdf_path=location,
                        chunk_size=pdf_chunk_size,
                        chunk_overlap=pdf_chunk_overlap,
                        model=pdf_embedding_model
                    )

                    llm = create_model(
                        gemini_key=gemini_key,
                        model_name=llm_model,
                        temperature=0.2
                    )

                    st.session_state.faiss_store = faiss_store
                    st.session_state.llm = llm
                    st.write("FAISS store created with the following details:")
                    st.write(faiss_store)
                    st.session_state.messages.append({"role": "assistant", "content": "FAISS store created successfully! You can now start chatting with the bot."})
                    st.session_state.messages.append({"role": "assistant", "content": WELCOME_MESSAGE})
                except Exception as e:
                    st.error(f"Error creating FAISS store: {e}")
        

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Write your query here ..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if "faiss_store" in st.session_state and "llm" in st.session_state:
            response = get_response(
                llm=st.session_state.llm,
                faiss_store=st.session_state.faiss_store,
                query=prompt,
                history=st.session_state.messages
            )
        else:
            response = "An Error occurred while processing your request. Please ensure the bot is started correctly."
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})


# On terminal exit remove the temp pdf files
