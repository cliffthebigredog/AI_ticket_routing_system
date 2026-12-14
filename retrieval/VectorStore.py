"""Build and query the Homework 5 LanceDB vector store."""

import json
import os
from pathlib import Path

import lancedb
from fastembed import TextEmbedding
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError


MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REPOSITORY = "qdrant/bge-small-en-v1.5-onnx-q"
MODEL_REVISION = "52398278842ec682c6f32300af41344b1c0b0bb2"
MODEL_FILES = (
    "config.json",
    "model_optimized.onnx",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
TABLE_NAME = "homework5_chunks"
EMBEDDING_BATCH_SIZE = 32


class VectorStore:
    """Small interface around the course embedding model and LanceDB."""

    def __init__(self, database_path: str | Path) -> None:
        self._database = lancedb.connect(database_path)

        # In Docker this points to the model downloaded during image build.
        # Outside Docker, retain the Homework 5 cache/download behaviour.
        configured_model_path = os.getenv("EMBEDDING_MODEL_PATH")
        if configured_model_path:
            model_path = Path(configured_model_path)
            if not model_path.is_dir():
                raise FileNotFoundError(
                    f"Configured embedding model directory does not exist: {model_path}"
                )
            local_files_only = True
        else:
            try:
                model_path = snapshot_download(
                    repo_id=MODEL_REPOSITORY,
                    revision=MODEL_REVISION,
                    allow_patterns=MODEL_FILES,
                    local_files_only=True,
                )
            except LocalEntryNotFoundError:
                model_path = snapshot_download(
                    repo_id=MODEL_REPOSITORY,
                    revision=MODEL_REVISION,
                    allow_patterns=MODEL_FILES,
                )
            local_files_only = True

        self._embedder = TextEmbedding(
            model_name=MODEL_NAME,
            specific_model_path=str(model_path),
            cache_dir=str(model_path),
            local_files_only=local_files_only,
        )

    def validate(self) -> None:
        """Raise an error if the expected persisted table is unavailable."""
        self._database.open_table(TABLE_NAME)

    def build(self, records: list[dict]) -> None:
        """Embed prepared Task 5 records and save them in LanceDB."""
        if not records:
            raise ValueError("records must contain at least one prepared chunk")

        chunk_ids = [record["id"] for record in records]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("every record must have a unique chunk_id")

        vectors = list(
            self._embedder.embed(
                [record["embedding_text"] for record in records],
                batch_size=EMBEDDING_BATCH_SIZE,
            )
        )

        stored_records = [
            {
                "chunk_id": record["id"],
                "vector": vector.tolist(),
                "content": record["content"],
                "metadata": json.dumps(record["metadata"]),
            }
            for record, vector in zip(records, vectors, strict=True)
        ]

        self._database.create_table(
            TABLE_NAME,
            stored_records,
            mode="overwrite",
        )

    def query(self, ticket_body: str, top_k: int = 5) -> list[dict]:
        """Return the top-ranked chunks for a ticket."""
        if not isinstance(ticket_body, str) or not ticket_body.strip():
            raise ValueError("ticket_body must not be empty")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_vector = next(iter(self._embedder.query_embed(ticket_body)))
        table = self._database.open_table(TABLE_NAME)
        matches = (
            table.search(query_vector)
            .distance_type("cosine")
            .limit(top_k)
            .to_list()
        )

        return [
            {
                "rank": rank,
                "chunk_id": match["chunk_id"],
                "distance": float(match["_distance"]),
                "content": match["content"],
                "metadata": json.loads(match["metadata"]),
            }
            for rank, match in enumerate(matches, start=1)
        ]
