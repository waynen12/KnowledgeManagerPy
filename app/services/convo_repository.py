from typing import List, Dict, Any
from pymongo import MongoClient
from datetime import datetime
import uuid


class ConversationRepository:
    """
    Mongo-backed conversation persistence.
    Stores documents in 'conversations' collection:
      {
        _id: "<cid>",
        messages: [{ role, content, timestamp }]
      }
    """

    def __init__(self, conn_str: str, db_name: str = "knowledge"):
        self.client = MongoClient(conn_str) if conn_str else MongoClient()
        self.db = self.client[db_name]
        self.col = self.db["conversations"]

    def create(self) -> str:
        cid = str(uuid.uuid4())
        self.col.insert_one({"_id": cid, "messages": []})
        return cid

    def append(self, cid: str, role: str, content: str) -> None:
        self.col.update_one(
            {"_id": cid},
            {"$push": {"messages": {"role": role, "content": content, "timestamp": datetime.utcnow().isoformat()}}},
            upsert=True,
        )

    def get(self, cid: str) -> List[Dict[str, Any]]:
        doc = self.col.find_one({"_id": cid}) or {"messages": []}
        return doc.get("messages", [])

    def delete_all(self) -> None:
        self.col.drop()
