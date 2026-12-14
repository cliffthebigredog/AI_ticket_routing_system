FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY router_api.py .
COPY routing_service.py .
COPY classifier.py .
COPY model/ ./model/

CMD ["uvicorn", "router_api:app", "--host", "0.0.0.0", "--port", "8000"]