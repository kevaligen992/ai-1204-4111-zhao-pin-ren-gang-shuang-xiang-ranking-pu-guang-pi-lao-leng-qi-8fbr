FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    BILATERAL_DB_PATH=/tmp/job_bilateral_rerank.sqlite3 \
    BILATERAL_POLICY_PATH=/app/configs/bilateral_policy.json

COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data
COPY tests ./tests

EXPOSE 8000

CMD ["python3", "-m", "job_bilateral_rerank.api", "--host", "0.0.0.0", "--port", "8000"]
