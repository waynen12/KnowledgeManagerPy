from typing import List, Dict, Any
from pymongo import MongoClient
from pymongo.collection import Collection
from .base import VectorStoreStrategy


class MongoVectorStoreStrategy(VectorStoreStrategy):
    def __init__(self, conn_str: str, db_name: str = "knowledge", index_name: str = "vector_index"):
        self.client = MongoClient(conn_str)
        self.db = self.client[db_name]
        self.index_name = index_name

    def _col(self, name: str) -> Collection:
        return self.db[name]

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

    async def upsert(self, collection: str, key: str, text: str, vector: List[float]) -> None:
        meta = self._derive_metadata_from_key(key)
        doc = {
            "_id": key,
            "text": text,
            "vector": vector,
            **meta
        }
        self._col(collection).replace_one({"_id": key}, doc, upsert=True)

    async def search(self, collection: str, vector: List[float], limit: int, min_score: float) -> List[Dict[str, Any]]:
        pipeline = [
            {
                "$vectorSearch": {
                    "index": self.index_name,
                    "path": "vector",
                    "queryVector": vector,
                    "numCandidates": max(limit * 10, 50),
                    "limit": limit
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "text": 1,
                    "source": 1,
                    "chunkOrder": 1,
                    "tags": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        cursor = self._col(collection).aggregate(pipeline)
        results: List[Dict[str, Any]] = []
        for doc in cursor:
            score = float(doc.get("score", 0.0))
            if score >= min_score:
                results.append({
                    "text": doc.get("text", ""),
                    "source": doc.get("source", ""),
                    "chunkOrder": int(doc.get("chunkOrder", 0)),
                    "tags": doc.get("tags", ""),
                    "score": score
                })
        return sorted(results, key=lambda x: x["score"], reverse=True)

    async def list_collections(self) -> List[str]:
        names = self.db.list_collection_names()
        # exclude system collections and conversation store
        return [n for n in names if not n.startswith("system.") and n != "conversations"]

    async def delete_collection(self, collection: str) -> None:
        self._col(collection).drop()

    async def collection_exists(self, collection: str) -> bool:
        return collection in self.db.list_collection_names()
