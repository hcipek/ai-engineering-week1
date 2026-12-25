import logging

from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm.base import LLMError
from app.services.llm_service import generate_answer

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        return await generate_answer(request.message)
    except LLMError as e:
        logger.exception("LLM request failed: %s", str(e))
        raise HTTPException(status_code=502, detail="AI provider request failed.")