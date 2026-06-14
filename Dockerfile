FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt requirements.lock pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.lock

COPY hcm_agent ./hcm_agent
COPY scripts ./scripts
COPY docs ./docs
COPY n8n ./n8n
COPY tests ./tests

EXPOSE 8000

CMD ["uvicorn", "hcm_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
