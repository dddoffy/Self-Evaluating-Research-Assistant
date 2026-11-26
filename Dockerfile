FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV PORT=8080 \
    GOOGLE_CLOUD_PROJECT=209161055461 \
    GOOGLE_CLOUD_LOCATION=global \
    GEMINI_MODEL=gemini-3.8-flash

CMD ["sh", "-c", "python3 -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]