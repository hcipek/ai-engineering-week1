from app.schemas.chat import ChatResponse
from app.services.llm.factory import get_provider

client = get_provider()

async def generate_answer(message: str) -> ChatResponse:
    response = await client.generate(message)
    
    return response