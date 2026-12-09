FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --uid 10001 --create-home appuser \
    && mkdir -p /app/data/artifacts /app/data/ssh \
    && chown -R appuser:appuser /app/data \
    && chmod 700 /app/data/ssh
USER appuser
EXPOSE 8000
