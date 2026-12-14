FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_MODEL_PATH=/app/models/embedding_model \
    RERANK_MODEL_PATH=/app/models/reranking_model

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p "${EMBEDDING_MODEL_PATH}" \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='qdrant/bge-small-en-v1.5-onnx-q', revision='52398278842ec682c6f32300af41344b1c0b0bb2', allow_patterns=['config.json','model_optimized.onnx','special_tokens_map.json','tokenizer.json','tokenizer_config.json'], local_dir='${EMBEDDING_MODEL_PATH}')"

RUN mkdir -p "${RERANK_MODEL_PATH}" \
    && python -c "from huggingface_hub import snapshot_download; \
    snapshot_download( \
        repo_id='Xenova/ms-marco-MiniLM-L-6-v2', \
        revision='a09144355adeed5f58c8ed011d209bf8ee5a1fec', \
        allow_patterns=[ \
            'config.json', \
            'onnx/model.onnx', \
            'special_tokens_map.json', \
            'tokenizer.json', \
            'tokenizer_config.json', \
            'vocab.txt' \
        ], \
        local_dir='${RERANK_MODEL_PATH}' \
    )"

COPY retrieval_api.py .
COPY retrieval_service.py .
COPY VectorStore.py .
COPY data/ ./data/
COPY reranker.py .

CMD ["uvicorn", "retrieval_api:app", "--host", "0.0.0.0", "--port", "8000"]
