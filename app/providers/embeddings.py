from typing import Optional
from langchain_openai import OpenAIEmbeddings


def create_embeddings(model_name: str, api_key: Optional[str]):
    """
    Factory for embeddings model. Defaults to OpenAI embeddings as per plan.
    """
    return OpenAIEmbeddings(model=model_name, api_key=api_key)
