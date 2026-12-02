# Optional: FastAPI backend + HTML frontend in one container.
# (Not needed for Streamlit Community Cloud.)
#   docker build -t sonoseg .
#   docker run -p 8000:8000 sonoseg      -> http://localhost:8000
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY core core
COPY api api
COPY frontend frontend
COPY weights weights

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
