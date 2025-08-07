import os
from app.config.settings import Settings
from app.vectorstores.qdrant_strategy import QdrantVectorStoreStrategy
from app.vectorstores.mongo_strategy import MongoVectorStoreStrategy
from app.services.knowledge_manager import KnowledgeManager
from app.services.convo_repository import ConversationRepository


def build_services():
    """
    Builds and returns (cfg, knowledgeManager, conversationRepository) based on config.
    Vector store defaults to Qdrant per defaults.yaml but can switch to Mongo via config.
    """
    settings = Settings()
    cfg = settings.get()

    # Choose vector store
    provider = str(cfg["vectorStore"]["provider"]).lower()
    if provider == "qdrant":
        vs = QdrantVectorStoreStrategy(
            host=cfg["vectorStore"]["qdrant"]["host"],
            port=cfg["vectorStore"]["qdrant"]["httpPort"],
            https=cfg["vectorStore"]["qdrant"]["https"],
            api_key=cfg["vectorStore"]["qdrant"]["apiKey"],
            vector_size=cfg["vectorStore"]["qdrant"]["vectorSize"],
            distance=cfg["vectorStore"]["qdrant"]["distance"],
        )
    else:
        vs = MongoVectorStoreStrategy(
            conn_str=cfg["vectorStore"]["mongo"]["connectionString"],
            db_name=cfg["vectorStore"]["mongo"]["databaseName"],
            index_name=cfg["vectorStore"]["mongo"]["searchIndexName"],
        )

    # Optional: expose MongoDB Atlas Admin API keys (if you later wire index management, etc.)
    os.environ.setdefault("MONGODB_API_KEY", os.getenv("MONGODB_API_KEY", ""))
    os.environ.setdefault("MONGODB_PUBLIC_API_KEY", os.getenv("MONGODB_PUBLIC_API_KEY", ""))

    km = KnowledgeManager(
        vector_store=vs,
        embedding_model=cfg["chatComplete"]["textEmbeddingModelName"],
        openai_key=os.getenv("OPENAI_API_KEY"),
        line_tokens=cfg["chunking"]["lineTokens"],
        para_tokens=cfg["chunking"]["paragraphTokens"],
        overlap=cfg["chunking"]["overlap"],
    )

    # Conversation repository prefers env var if present; falls back to config
    mongo_conn = os.getenv("MONGODB_CONNECTION_STRING") or cfg["vectorStore"]["mongo"]["connectionString"]
    repo = ConversationRepository(conn_str=mongo_conn)

    return cfg, km, repo
