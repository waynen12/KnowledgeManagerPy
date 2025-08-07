from typing import List, Dict, Any, Optional
import uuid
import hashlib
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from .base import VectorStoreStrategy


class QdrantVectorStoreStrategy(VectorStoreStrategy):
    def __init__(self, host: str = "localhost", port: int = 6333, https: bool = False,
                 api_key: Optional[str] = None, vector_size: int = 1536, distance: str = "Cosine"):
        self.client = QdrantClient(host=host, port=port, https=https, api_key=api_key)
        self.vector_size = vector_size
        self.distance = Distance.COSINE if str(distance).lower() == "cosine" else Distance.DOT

    async def _ensure_collection(self, collection: str):
        try:
            self.client.get_collection(collection_name=collection)
        except Exception:
            # Delete collection if it exists but was created with wrong ID type
            try:
                self.client.delete_collection(collection_name=collection)
            except:
                pass
            
            # Force recreation with settings that allow string IDs
            # Use recreate_collection which should match .NET behavior
            self.client.recreate_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=self.vector_size, distance=self.distance)
            )

    @staticmethod
    def _derive_metadata_from_key(key: str) -> Dict[str, Any]:
        source = key
        chunk_order = 0
        if "-p" in key:
            try:
                parts = key.split("-p")
                source = parts[0]
                chunk_order = int(parts[1])
            except Exception:
                chunk_order = 0
        return {"source": source, "chunkOrder": chunk_order, "tags": ""}
    
    @staticmethod
    def _string_key_to_uuid(key: str) -> str:
        """
        Convert string key to deterministic UUID that both Python and .NET can generate.
        Both systems can use the same logic: MD5 hash of key -> UUID format
        """
        # Create deterministic UUID from string key
        hash_bytes = hashlib.md5(key.encode('utf-8')).digest()
        # Convert to UUID format (this is deterministic for same input)
        deterministic_uuid = str(uuid.UUID(bytes=hash_bytes))
        return deterministic_uuid

    async def upsert(self, collection: str, key: str, text: str, vector: List[float]) -> None:
        await self._ensure_collection(collection)
        meta = self._derive_metadata_from_key(key)
        # Convert string key to deterministic UUID for compatibility
        uuid_id = self._string_key_to_uuid(key)
        # Align payload structure to match .NET QdrantRecord structure
        payload = {
            "Text": text,
            "DocumentKey": key,  # Match C# property name
            "Source": meta["source"],
            "ChunkOrder": meta["chunkOrder"],  # Match C# casing
            "Tags": meta["tags"]
        }
        self.client.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=uuid_id,  # Use deterministic UUID
                    vector=vector,
                    payload=payload
                )
            ]
        )

    async def search(self, collection: str, vector: List[float], limit: int, min_score: float) -> List[Dict[str, Any]]:
        res = self.client.search(collection_name=collection, query_vector=vector, limit=limit)
        results: List[Dict[str, Any]] = []
        for r in res:
            score = float(getattr(r, "score", 0.0) or 0.0)
            if score >= min_score:
                payload = r.payload or {}
                results.append({
                    "text": payload.get("Text", ""),  # Match C# property names
                    "source": payload.get("Source", ""),
                    "chunkOrder": int(payload.get("ChunkOrder", 0)),
                    "tags": payload.get("Tags", ""),
                    "score": score
                })
        return sorted(results, key=lambda x: x["score"], reverse=True)

    async def list_collections(self) -> List[str]:
        info = self.client.get_collections()
        return [c.name for c in info.collections]

    async def delete_collection(self, collection: str) -> None:
        self.client.delete_collection(collection)

    async def collection_exists(self, collection: str) -> bool:
        try:
            self.client.get_collection(collection_name=collection)
            return True
        except Exception:
            return False
