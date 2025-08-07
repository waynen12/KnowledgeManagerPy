import os
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.providers.embeddings import create_embeddings
from app.vectorstores.base import VectorStoreStrategy


class KnowledgeManager:
    """
    Manages ingestion (load → chunk → embed → upsert) and retrieval (embed query → vector search).
    """

    def __init__(
        self,
        vector_store: VectorStoreStrategy,
        embedding_model: str,
        openai_key: str | None,
        line_tokens: int,
        para_tokens: int,
        overlap: int,
    ):
        self.vector_store = vector_store
        self.embeddings = create_embeddings(embedding_model, openai_key)
        # Simple token→char approximation; tune as needed
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=para_tokens * 20,
            chunk_overlap=overlap * 20,
            separators=["\n\n", "\n", " ", ""],
        )
        self.line_tokens = line_tokens
        self.para_tokens = para_tokens
        self.overlap = overlap

    async def save_to_memory(self, document_path: str, collection_name: str):
        text = await self._load_text(document_path)
        if not text or not text.strip():
            raise ValueError("Empty or invalid document")

        # chunk
        chunks: List[str] = self.splitter.split_text(text)

        # embed + upsert
        file_id = os.path.splitext(os.path.basename(document_path))[0]
        for i, chunk in enumerate(chunks):
            key = f"{file_id}-p{i:04d}"
            vector = await self.embeddings.aembed_query(chunk)
            await self.vector_store.upsert(collection_name, key, chunk, vector)

    async def search(self, collection_name: str, query: str, limit: int, min_score: float):
        vector = await self.embeddings.aembed_query(query)
        return await self.vector_store.search(collection_name, vector, limit, min_score)

    async def _load_text(self, path: str) -> str:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            import pypdf
            reader = pypdf.PdfReader(path)
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        if ext == ".docx":
            # Extract paragraph text from DOCX; simple block-preserving join
            try:
                from docx import Document  # python-docx
            except Exception as e:
                raise ValueError("DOCX support requires the 'python-docx' package. Install with: pip install python-docx") from e
            doc = Document(path)
            blocks = []
            for p in doc.paragraphs:
                t = (p.text or "").strip()
                if t:
                    blocks.append(t)
            return "\n\n".join(blocks)
        if ext in (".md", ".markdown", ".txt"):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        raise ValueError(f"Unsupported file type: {ext}")
