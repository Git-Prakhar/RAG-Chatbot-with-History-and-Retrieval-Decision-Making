# LangChain RAG Bot — AI Maina

A Retrieval-Augmented Generation (RAG) chatbot built with LangChain and Streamlit for exploring internal documents of a company "AI Maina". Test PDF documents are available in the `test pdfs/` folder.

## Features
- Uses a streamlit interface for chat.
- Takes PDF document input and builds a FAISS vector store for retrieval.
- Uses Gemini LLM to decide when to retrieve information from the vector store using LangChain Tools.
- Uses Gemini LLM for generating responses based on retrieved context.
- Maintains chat history for context-aware conversations.
- Simple and modular code structure for easy customization.

## Requirements
All Python dependencies are listed in `requirements.txt`.

## Quickstart

1. Clone the repo (or open the project folder).
2. Create and activate a virtual environment:
    - Windows: `python -m venv .venv && .venv\Scripts\activate`
    - macOS/Linux: `python -m venv .venv && source .venv/bin/activate`
3. Install dependencies:
    ```
    pip install -r requirements.txt
    ```
4. Run the app:
    ```
    streamlit run app.py
    ```
5. Use the PDFs in the `test pdfs/` folder for testing ingestion or add your own.
6. **If you are adding your own PDFs, ensure that the `utils/prompt.py`'s prompt templates are updated to reflect the context of your documents.**

## Project structure
- app.py — Streamlit app / entrypoint
- requirements.txt — Python dependencies
- test pdfs/ — sample PDFs used for testing and ingestion
- temp_pdf/ - temporary storage for uploaded PDFs
- utils/
  - gemini_bot.py — core logic for interacting with Gemini LLM and retrieval
  - prompt.py — prompt templates for initial decision and system prompts
  - faiss_store.py — FAISS vector store creation and management
  - llm_tools.py — Langchain Tool definitions for LLM interactions
- README.md — this file

## Troubleshooting
- Incase of any issues, post them in the repository issues. I will try to address them as soon as possible.

## Contributing
Report issues or feature requests via the repository issues. Keep changes small and include tests where applicable.

## Contact
Use repository issues for questions or support regarding this project.