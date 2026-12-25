from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="AI Engineering API", 
    version="1.0.0", 
    description="A simple LLM-powered chat API"
)

app.include_router(
    router, 
    prefix="/api/v1", 
    tags=["Chat"]
)

@app.get("/health")
async def health_check():
    return {"status": "healthy"}