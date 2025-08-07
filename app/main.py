from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
import yaml


def create_app() -> FastAPI:
    app = FastAPI(title="Knowledge API (Python/LangChain)", version="v1")

    # Load CORS from defaults.yaml to mirror original behavior
    with open("app/config/defaults.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cors = cfg.get("cors", {})
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors.get("allowedOrigins", []),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=cors.get("allowedHeaders", ["*"]),
        max_age=cors.get("maxAgeHours", 8) * 3600,
    )

    app.include_router(router)
    return app


app = create_app()
