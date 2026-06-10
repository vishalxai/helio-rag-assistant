"""FastAPI service: POST /query -> grounded answer + sources + tool trace.

The KB is ingested into Qdrant once at startup (lifespan). With the default
in-memory Qdrant that takes one embedding call; pointing QDRANT_URL at a server
makes ingestion idempotent against it instead.

The response includes the tool-call trace deliberately: it makes the agentic
path auditable (and lets the eval assert the calculator really ran with
RAG-sourced arguments, not that the model guessed the number).
"""
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel

from app.agent import answer_query
from app.ingest import build_client, ingest
from app.kb import DOCUMENTS

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = build_client()
    ingest(client)
    logger.info("Ingested %d KB documents into Qdrant", len(DOCUMENTS))
    app.state.qdrant = client
    yield


app = FastAPI(title="Helio RAG Support Assistant", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str


class ToolCallTrace(BaseModel):
    name: str
    arguments: dict
    result: dict


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    tool_calls: list[ToolCallTrace] = []


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    result = answer_query(app.state.qdrant, request.question)
    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        tool_calls=[ToolCallTrace(**asdict(t)) for t in result.tool_calls],
    )
