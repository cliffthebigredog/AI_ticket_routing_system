FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY workflow.py .
COPY workflow_api.py .
COPY service_clients.py .
COPY llm_service.py .
COPY trace_logger.py .
COPY workflow_record_store.py .
COPY ui/ ./ui/
COPY ui_workflow_api.py .

RUN mkdir -p /app/logs

EXPOSE 8000

CMD ["uvicorn", "ui_workflow_api:app", "--host", "0.0.0.0", "--port", "8000"]
