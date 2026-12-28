"""
FastAPI service for the support agent.
Run:  uvicorn app.main:app --reload   ->   http://localhost:8000/docs
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import rag, agent


class ChatRequest(BaseModel):
    message: str = Field(..., examples=["What is your return policy?"])


class ChatResponse(BaseModel):
    answer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    rag.index_documents()   # index the knowledge base once on startup
    yield


app = FastAPI(title="Nimbus AI Support Agent",
              description="A support agent that answers from company docs (RAG), looks up "
                          "live orders, and files tickets. Runs locally on Ollama.",
              version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": rag.count()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    return agent.chat(req.message)
