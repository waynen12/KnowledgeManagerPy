from app.models.dto import ChatRequestDto, ChatResponseDto
from app.services.convo_repository import ConversationRepository
from app.services.knowledge_manager import KnowledgeManager
from app.providers.llm_factory import create_llm
from app.services.markdown_stripper import to_plain


class ChatService:
    def __init__(self, repo: ConversationRepository, manager: KnowledgeManager, cfg: dict, api_keys: dict):
        self.repo = repo
        self.manager = manager
        self.cfg = cfg
        self.api_keys = api_keys

    async def get_reply(self, dto: ChatRequestDto) -> ChatResponseDto:
        # ensure conversation id
        cid = dto.conversationId or self.repo.create()

        # choose model and temperature
        temp = self.cfg["chatComplete"]["defaultTemperature"] if dto.temperature == -1 else dto.temperature
        provider = dto.provider
        model_map = {
            "OpenAi": self.cfg["chatComplete"]["openAiModel"],
            "Google": self.cfg["chatComplete"]["googleModel"],
            "Anthropic": self.cfg["chatComplete"]["anthropicModel"],
            "Ollama": self.cfg["chatComplete"]["ollamaModel"],
        }
        llm = create_llm(provider, model_map[provider], temp, self.api_keys, self.cfg["chatComplete"].get("ollamaBaseUrl"))

        # build context via retrieval if knowledgeId supplied
        context_block = ""
        if dto.knowledgeId:
            results = await self.manager.search(dto.knowledgeId, dto.message, limit=7, min_score=0.6)
            # concatenate texts in score order
            context_block = "\n\n".join([r["text"] for r in results])

        # prompt construction
        system = "You are a helpful assistant. Use the provided context to answer. If unknown, say you don't know."
        if dto.useExtendedInstructions:
            system += " When coding, provide concise, compilable examples and mention assumptions."
        prompt = f"{system}\n\nContext:\n{context_block}\n\nUser: {dto.message}\nAssistant:"

        # simple history inclusion: last N messages as plain concatenation
        history = self.repo.get(cid)
        history_text = "\n".join([f'{m.get("role","user")}: {m.get("content","")}' for m in history[-16:]])

        # call model (LangChain ChatModels support ainvoke on message string)
        completion = await llm.ainvoke(history_text + "\n" + prompt)
        reply_text = getattr(completion, "content", str(completion))

        # persist
        self.repo.append(cid, "user", dto.message)
        self.repo.append(cid, "assistant", reply_text)

        # optional strip markdown
        if dto.stripMarkdown:
            reply_text = to_plain(reply_text)

        return ChatResponseDto(conversationId=cid, reply=reply_text)
