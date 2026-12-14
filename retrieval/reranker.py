import math
import os
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"

MODEL_REPOSITORY = "Xenova/ms-marco-MiniLM-L-6-v2"

MODEL_REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"

MODEL_FILES = [
    "config.json",
    "onnx/model.onnx",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
]

BATCH_SIZE = 8

REQUIRED_CANDIDATE_FIELDS = {
    "rank",
    "chunk_id",
    "distance",
    "content",
    "metadata",
}


# --------------------------------------------------
# Reranker
# --------------------------------------------------

class Reranker:
    """Rerank retrieved evidence using a cross-encoder."""

    def __init__(self) -> None:
        model_path = self._resolve_model_path()

        self._model = TextCrossEncoder(
            model_name=MODEL_NAME,
            specific_model_path=str(model_path),
            local_files_only=True,
            providers=["CPUExecutionProvider"],
            lazy_load=False,
        )

    @staticmethod
    def _resolve_model_path() -> Path:
        """Resolve the local model directory or download the pinned model."""

        configured_path = os.getenv("RERANK_MODEL_PATH")

        if configured_path is not None:
            model_path = Path(configured_path)

            if not model_path.is_dir():
                raise RuntimeError(
                    f"Reranking model directory does not exist: "
                    f"{model_path}"
                )

        else:
            try:
                model_path = Path(
                    snapshot_download(
                        repo_id=MODEL_REPOSITORY,
                        revision=MODEL_REVISION,
                        allow_patterns=MODEL_FILES,
                        local_files_only=True,
                    )
                )

            except LocalEntryNotFoundError:
                model_path = Path(
                    snapshot_download(
                        repo_id=MODEL_REPOSITORY,
                        revision=MODEL_REVISION,
                        allow_patterns=MODEL_FILES,
                    )
                )

        missing_files = [
            filename
            for filename in MODEL_FILES
            if not (model_path / filename).is_file()
        ]

        if missing_files:
            raise RuntimeError(
                f"Reranking model files are missing: {missing_files}"
            )

        return model_path

    def rerank(
        self,
        ticket_body: str,
        candidates: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """Score candidates and return the top-ranked passages."""

        self._validate_inputs(
            ticket_body=ticket_body,
            candidates=candidates,
            top_k=top_k,
        )

        if not candidates:
            return []

        passages = [
            candidate["content"]
            for candidate in candidates
        ]

        # Generate one relevance score per candidate.
        try:
            scores = list(
                self._model.rerank(
                    query=ticket_body,
                    documents=passages,
                    batch_size=BATCH_SIZE,
                )
            )

        except Exception as exc:
            raise RuntimeError(
                "Reranking inference failed."
            ) from exc

        if len(scores) != len(candidates):
            raise RuntimeError(
                "Reranking score count does not match "
                "candidate count."
            )

        ranked_candidates = []

        for candidate, score in zip(candidates, scores):

            try:
                rerank_score = float(score)

            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(
                    "Reranking returned an invalid score."
                ) from exc

            if not math.isfinite(rerank_score):
                raise RuntimeError(
                    "Reranking returned a non-finite score."
                )

            # Preserve the original candidate.
            ranked_candidate = candidate.copy()

            ranked_candidate["original_rank"] = candidate["rank"]
            ranked_candidate["rerank_score"] = rerank_score

            ranked_candidates.append(ranked_candidate)

        # Higher relevance scores are ranked first.
        # Original rank is used to resolve identical scores.
        ranked_candidates.sort(
            key=lambda candidate: (
                -candidate["rerank_score"],
                candidate["original_rank"],
            )
        )

        selected_candidates = ranked_candidates[:top_k]

        # Assign final evidence ranks.
        for rank, candidate in enumerate(
            selected_candidates,
            start=1,
        ):
            candidate["rank"] = rank

        return selected_candidates

    @staticmethod
    def _validate_inputs(
        ticket_body: str,
        candidates: list[dict],
        top_k: int,
    ) -> None:
        """Validate the reranking input contract."""

        if not isinstance(ticket_body, str):
            raise TypeError("ticket_body must be a string.")

        if not ticket_body.strip():
            raise ValueError("ticket_body must not be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not isinstance(candidates, list):
            raise TypeError("candidates must be a list.")

        for candidate in candidates:

            if not isinstance(candidate, dict):
                raise TypeError(
                    "Each candidate must be a dictionary."
                )

            missing_fields = (
                REQUIRED_CANDIDATE_FIELDS - candidate.keys()
            )

            if missing_fields:
                raise ValueError(
                    f"Candidate is missing required fields: "
                    f"{sorted(missing_fields)}"
                )

            rank = candidate["rank"]

            if (
                not isinstance(rank, int)
                or isinstance(rank, bool)
                or rank <= 0
            ):
                raise ValueError(
                    "Candidate rank must be a positive integer."
                )

            content = candidate["content"]

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    "Candidate content must be a non-empty string."
                )