from fastapi import FastAPI
from fastapi.concurrency import asynccontextmanager

from app.api.routes import router
from app.services.llm.provider_factory import get_provider

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Application startup
    app.state.llm_provider = get_provider()

    yield

    # Application shutdown
    await app.state.llm_provider.close()

app = FastAPI(
    title="AI Engineering API", 
    version="1.0.0", 
    description="A simple LLM-powered chat API",
    lifespan=lifespan
)

app.include_router(
    router, 
    prefix="/api/v1", 
    tags=["Chat"]
)

@app.get("/health")
async def health_check():
    return {"status": "healthy"}