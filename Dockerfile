FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    OPENBRICK_HOST=0.0.0.0 \
    OPENBRICK_PORT=7860

COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/
COPY app.py ./

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[ui,databricks,ai]"

EXPOSE 7860

CMD ["python", "app.py"]
