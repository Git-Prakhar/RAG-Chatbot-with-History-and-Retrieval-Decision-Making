from langchain_core.tools import tool
from pydantic import BaseModel
from typing import Any

@tool
def retrieve_data(faiss_store: Any, query: str) -> str:
    """
    Retrieve relevant documents from the FAISS store based on the query.
    """
    docs = faiss_store.similarity_search(query, k=3)
    return '\n'.join([doc.page_content for doc in docs])