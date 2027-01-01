from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_openai import ChatOpenAI
from rag_study.app.ai.llm import get_llm
from app.main import answer
from rag_study.app.schemas.schemas import ChatRequest, ChatResponse


router = APIRouter()

@router.post("/ask")
def ask(payload: ChatRequest,llm: Annotated[ChatOpenAI,Depends(get_llm)]):
    return ChatResponse(answer=answer(payload.question,llm=llm))