import math
from pathlib import Path

from VectorStore import VectorStore
from reranker import Reranker


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

VECTOR_DB_PATH = (
    BASE_DIR / "data" / "homework5_vector_store"
)

REQUIRED_EVIDENCE_FIELDS = {
    "rank",
    "chunk_id",
    "distance",
    "content",
    "metadata",
}


# --------------------------------------------------
# Retrieval service
# --------------------------------------------------

class RetrievalService:

    def __init__(
        self,
        top_k: int,
        rerank_enabled: bool = True,
        candidate_k: int = 20,
    ) -> None:

        # Validate configuration.
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not isinstance(rerank_enabled, bool):
            raise TypeError("rerank_enabled must be a boolean.")

        if (
            not isinstance(candidate_k, int)
            or isinstance(candidate_k, bool)
        ):
            raise TypeError("candidate_k must be an integer.")

        if candidate_k <= 0:
            raise ValueError(
                "candidate_k must be greater than zero."
            )

        if rerank_enabled and candidate_k <= top_k:
            raise ValueError(
                "candidate_k must be greater than top_k "
                "when reranking is enabled."
            )

        self.top_k = top_k
        self.rerank_enabled = rerank_enabled
        self.candidate_k = candidate_k

        # Initialize the existing vector store.
        try:
            self.vector_store = VectorStore(VECTOR_DB_PATH)
            self.vector_store.validate()

        except Exception as exc:
            raise RuntimeError(
                "Vector store initialization failed."
            ) from exc

        if not callable(
            getattr(self.vector_store, "query", None)
        ):
            raise RuntimeError(
                "Vector store query method is unavailable."
            )

        # Initialize the reranker only when enabled.
        self.reranker = None

        if self.rerank_enabled:
            try:
                self.reranker = Reranker()

            except Exception as exc:
                raise RuntimeError(
                    "Reranker initialization failed."
                ) from exc

    # --------------------------------------------------
    # Health check
    # --------------------------------------------------

    def health_check(self) -> dict[str, str]:

        try:
            if self.vector_store is None:
                raise RuntimeError(
                    "Vector store is unavailable."
                )

            if getattr(self.vector_store, "_embedder", None) is None:
                raise RuntimeError(
                    "Embedding model is unavailable."
                )

            if getattr(self.vector_store, "_database", None) is None:
                raise RuntimeError(
                    "Vector database is unavailable."
                )

            self.vector_store.validate()

            if self.rerank_enabled:
                if self.reranker is None:
                    raise RuntimeError(
                        "Reranker is unavailable."
                    )

                if getattr(self.reranker, "_model", None) is None:
                    raise RuntimeError(
                        "Reranking model is unavailable."
                    )

            return {
                "status": "healthy",
                "vector_store": "ready",
                "embedding_model": "ready",
                "reranker": (
                    "ready"
                    if self.rerank_enabled
                    else "disabled"
                ),
            }

        except Exception as exc:
            return {
                "status": "unhealthy",
                "message": str(exc),
            }

    # --------------------------------------------------
    # Evidence retrieval
    # --------------------------------------------------

    def retrieve_evidence(
        self,
        ticket_body: str,
    ) -> list[dict]:

        if not isinstance(ticket_body, str):
            raise TypeError("ticket_body must be a string.")

        if not ticket_body.strip():
            raise ValueError(
                "ticket_body must contain at least "
                "one non-whitespace character."
            )

        normalized_ticket_body = " ".join(
            ticket_body.split()
        )

        # Select the initial retrieval limit.
        retrieval_k = (
            self.candidate_k
            if self.rerank_enabled
            else self.top_k
        )

        # Retrieve semantic candidates.
        try:
            candidates = self.vector_store.query(
                ticket_body=normalized_ticket_body,
                top_k=retrieval_k,
            )

        except Exception as exc:
            raise RuntimeError(
                "Semantic evidence retrieval failed."
            ) from exc

        self._validate_evidence(candidates)

        # Apply reranking when enabled.
        if self.rerank_enabled:

            if self.reranker is None:
                raise RuntimeError(
                    "Reranker is unavailable."
                )

            try:
                results = self.reranker.rerank(
                    ticket_body=normalized_ticket_body,
                    candidates=candidates,
                    top_k=self.top_k,
                )

            except Exception as exc:
                raise RuntimeError(
                    "Evidence reranking failed."
                ) from exc

        else:
            # Preserve baseline retrieval order and add
            # the unified response fields.
            results = [
                {
                    **candidate,
                    "original_rank": candidate["rank"],
                    "rerank_score": None,
                }
                for candidate in candidates[:self.top_k]
            ]

        self._validate_evidence(
            results,
            final_results=True,
        )

        return results

    # --------------------------------------------------
    # Evidence validation
    # --------------------------------------------------

    def _validate_evidence(
        self,
        results: list[dict],
        final_results: bool = False,
    ) -> None:

        if not isinstance(results, list):
            raise RuntimeError(
                "Evidence retrieval must return a list."
            )

        if not results:
            raise RuntimeError(
                "Evidence retrieval returned no results."
            )

        if final_results and len(results) > self.top_k:
            raise RuntimeError(
                "Final evidence count exceeds top_k."
            )

        required_fields = REQUIRED_EVIDENCE_FIELDS.copy()

        if final_results:
            required_fields.update({
                "original_rank",
                "rerank_score",
            })

        for expected_rank, result in enumerate(
            results,
            start=1,
        ):

            if not isinstance(result, dict):
                raise RuntimeError(
                    "Each evidence result must be a dictionary."
                )

            missing_fields = required_fields - result.keys()

            if missing_fields:
                raise RuntimeError(
                    f"Evidence result is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            rank = result["rank"]

            if (
                not isinstance(rank, int)
                or isinstance(rank, bool)
                or rank != expected_rank
            ):
                raise RuntimeError(
                    "Evidence ranks must be sequential "
                    "and start from 1."
                )

            chunk_id = result["chunk_id"]

            if (
                not isinstance(chunk_id, str)
                or not chunk_id.strip()
            ):
                raise RuntimeError(
                    "Evidence chunk_id must be "
                    "a non-empty string."
                )

            distance = result["distance"]

            if (
                isinstance(distance, bool)
                or not isinstance(distance, (int, float))
                or not math.isfinite(distance)
            ):
                raise RuntimeError(
                    "Evidence distance must be "
                    "a finite numeric value."
                )

            content = result["content"]

            if (
                not isinstance(content, str)
                or not content.strip()
            ):
                raise RuntimeError(
                    "Evidence content must be "
                    "a non-empty string."
                )

            if not isinstance(result["metadata"], dict):
                raise RuntimeError(
                    "Evidence metadata must be a dictionary."
                )

            if final_results:
                original_rank = result["original_rank"]
                rerank_score = result["rerank_score"]

                if (
                    not isinstance(original_rank, int)
                    or isinstance(original_rank, bool)
                    or original_rank <= 0
                ):
                    raise RuntimeError(
                        "original_rank must be "
                        "a positive integer."
                    )

                if self.rerank_enabled:
                    if (
                        not isinstance(rerank_score, float)
                        or not math.isfinite(rerank_score)
                    ):
                        raise RuntimeError(
                            "rerank_score must be "
                            "a finite float."
                        )

                else:
                    if rerank_score is not None:
                        raise RuntimeError(
                            "rerank_score must be None "
                            "when reranking is disabled."
                        )

                    if original_rank != rank:
                        raise RuntimeError(
                            "original_rank must equal rank "
                            "when reranking is disabled."
                        )