from abc import ABC, abstractmethod
from typing import List, Dict, Any


class VectorStoreStrategy(ABC):
    @abstractmethod
    async def upsert(self, collection: str, key: str, text: str, vector: List[float]) -> None:
        """
        Insert or update a chunk document with its embedding vector and metadata.
        key should be a stable id like "fileId-p0001".
        """
        ...

    @abstractmethod
    async def search(self, collection: str, vector: List[float], limit: int, min_score: float) -> List[Dict[str, Any]]:
        """
        Vector search returning a list of dicts with keys: text, source, chunkOrder, tags, score.
        Results should be sorted by score desc and filtered by min_score.
        """
        ...

    @abstractmethod
    async def list_collections(self) -> List[str]:
        """
        Return list of collection names containing vectorized chunks.
        """
        ...

    @abstractmethod
    async def delete_collection(self, collection: str) -> None:
        """
        Drop or delete the backing collection in the vector store.
        """
        ...

    @abstractmethod
    async def collection_exists(self, collection: str) -> bool:
        """
        True if the collection exists in the vector store.
        """
        ...
