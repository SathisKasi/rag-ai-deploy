FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY rag-pdf-combined-api.py .
COPY sks_ai_combined.html .

EXPOSE 8000

CMD ["python", "rag-pdf-combined-api.py"]