"""FastAPI application factory."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from db.connection import get_db, close_db
from api.routes.health import router as health_router
from api.routes.rag    import router as rag_router
from api.routes.memory import router as memory_router

from dotenv import load_dotenv
load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_db()          # bootstrap schema on startup
    yield
    close_db()


app = FastAPI(
    title="RAG Memory System",
    description="End-to-end RAG with typed memory — implements the Oracle article architecture",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(rag_router)
app.include_router(memory_router)

app.mount("/static", StaticFiles(directory="ui"), name="static")


@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse("ui/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.server:app", host="0.0.0.0", port=8001, reload=True)
