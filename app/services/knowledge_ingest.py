import os
from app.services.knowledge_manager import KnowledgeManager
from app.util.file_validation import check_file


class KnowledgeIngestService:
    """
    Handles upload validation and delegates to KnowledgeManager for ingestion.
    """

    def __init__(self, manager: KnowledgeManager):
        self.manager = manager

    async def import_async(self, upload_file, collection_name: str):
        """
        upload_file: starlette.datastructures.UploadFile
        Saves to tmp, validates type, then ingests.
        """
        err = check_file(upload_file)
        if err:
            raise ValueError(err)

        tmp_path = f"/tmp/{upload_file.filename}"
        content = await upload_file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)

        try:
            await self.manager.save_to_memory(tmp_path, collection_name)
        finally:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass
