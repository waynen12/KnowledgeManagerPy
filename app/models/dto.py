from pydantic import BaseModel, Field
from typing import Optional, Literal

Provider = Literal["OpenAi", "Google", "Anthropic", "Ollama"]


class ChatRequestDto(BaseModel):
    knowledgeId: Optional[str] = None           # target collection; null for global chat (no retrieval)
    message: str                                 # user input
    temperature: float = Field(default=-1)       # -1 ⇒ server default; else override
    stripMarkdown: bool = False
    useExtendedInstructions: bool = False
    conversationId: Optional[str] = None         # null ⇒ new conversation
    provider: Provider = "OpenAi"                # per-request provider selection


class ChatResponseDto(BaseModel):
    conversationId: str
    reply: str


class KnowledgeSummaryDto(BaseModel):
    id: str
    name: str
    documentCount: int = 0
