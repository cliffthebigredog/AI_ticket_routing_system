"""FastAPI wrapper for the Homework 6 retrieval service."""
import os

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from retrieval_service import RetrievalService


def get_retrieval_config() -> tuple[int, bool, int]:
    top_k = int(os.getenv("RETRIEVAL_TOP_K", "5"))

    rerank_enabled_value = os.getenv(
        "RERANK_ENABLED", "true"
    ).strip().lower()

    if rerank_enabled_value not in {"true", "false"}:
        raise ValueError(
            "RERANK_ENABLED must be true or false."
        )

    rerank_enabled = rerank_enabled_value == "true"

    candidate_k = int(
        os.getenv("RERANK_CANDIDATE_K", "20")
    )

    return top_k, rerank_enabled, candidate_k

class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=False)

    ticket_body: str = Field(
        ...,
        description="Ticket text to use for evidence retrieval.",
    )


class EvidenceResult(BaseModel):
    rank: int
    chunk_id: str
    distance: float
    content: str
    metadata: dict[str, Any]
    original_rank: int
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    results: list[EvidenceResult]


@asynccontextmanager
async def lifespan(app: FastAPI):
    top_k, rerank_enabled, candidate_k = get_retrieval_config()

    app.state.retrieval_service = RetrievalService(
        top_k=top_k,
        rerank_enabled=rerank_enabled,
        candidate_k=candidate_k,
    )

    yield


app = FastAPI(
    title="Homework 9 Retrieval API",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    result = app.state.retrieval_service.health_check()
    
    if result["status"] != "healthy":
        raise HTTPException(
            status_code=503,
            detail=result["message"]
        )

    return result


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    ticket_body = request.ticket_body

    if not ticket_body.strip():
        raise HTTPException(
            status_code=422,
            detail="ticket_body must contain at least one non-whitespace character.",
        )

    try:
        results = app.state.retrieval_service.retrieve_evidence(ticket_body)
        return SearchResponse(results=results)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Evidence retrieval is temporarily unavailable.",
        ) from exc
