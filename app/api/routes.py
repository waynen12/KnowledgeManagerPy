from typing import List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from app.models.dto import ChatRequestDto, ChatResponseDto, KnowledgeSummaryDto
from app.api.deps import build_services
from app.services.knowledge_ingest import KnowledgeIngestService

router = APIRouter(prefix="/api", tags=["API"])

# Build services once at import (simple singleton-style wiring for this app)
cfg, km, repo = build_services()
ingest = KnowledgeIngestService(km)


@router.get("/knowledge", response_model=List[KnowledgeSummaryDto], tags=["Knowledge"])
async def list_knowledge():
    colls = await km.vector_store.list_collections()
    summaries = [KnowledgeSummaryDto(id=c, name=c, documentCount=0) for c in sorted(colls)]
    return summaries


@router.post("/knowledge", status_code=201, tags=["Knowledge"])
async def upload_knowledge(name: str = Form(...), files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    for f in files:
        await ingest.import_async(f, name)
    return JSONResponse(status_code=201, content={"id": name})


@router.delete("/knowledge/{id}", status_code=204, tags=["Knowledge"])
async def delete_knowledge(id: str):
    exists = await km.vector_store.collection_exists(id)
    if not exists:
        raise HTTPException(status_code=404, detail=f'Collection "{id}" not found.')
    await km.vector_store.delete_collection(id)
    return PlainTextResponse("", status_code=204)


@router.post("/chat", response_model=ChatResponseDto, tags=["Chat"])
async def chat(dto: ChatRequestDto):
    import os
    from app.services.chat_service import ChatService

    api_keys = {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY"),
        "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY"),
    }
    svc = ChatService(repo, km, cfg, api_keys)
    res = await svc.get_reply(dto)
    return res


@router.get("/ping", response_class=PlainTextResponse, tags=["Health"])
async def ping():
    return "pong"
