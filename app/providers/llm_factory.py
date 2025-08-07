from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama


def create_llm(provider: str, model: str, temperature: float, api_keys: dict, ollama_base_url: Optional[str] = None):
    """
    Returns a LangChain chat model instance based on provider string.
    provider: "OpenAi" | "Google" | "Anthropic" | "Ollama"
    """
    if provider == "OpenAi":
        return ChatOpenAI(model=model, temperature=temperature, api_key=api_keys.get("OPENAI_API_KEY"))
    if provider == "Google":
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=api_keys.get("GEMINI_API_KEY"))
    if provider == "Anthropic":
        return ChatAnthropic(model=model, temperature=temperature, api_key=api_keys.get("ANTHROPIC_API_KEY"))
    if provider == "Ollama":
        return ChatOllama(model=model, temperature=temperature, base_url=ollama_base_url)
    raise ValueError(f"Unsupported provider: {provider}")
