FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
COPY src/ src/
COPY tests/ tests/
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "demo.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
