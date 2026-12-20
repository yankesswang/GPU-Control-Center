FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --uid 10001 --create-home appuser \
    && mkdir -p /app/data/artifacts \
    && chown -R appuser:appuser /app/data
USER appuser
EXPOSE 8000
