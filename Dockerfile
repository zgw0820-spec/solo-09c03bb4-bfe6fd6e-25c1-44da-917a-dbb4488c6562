FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /srv

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# MAX_ACTIVATION_ROWS: hard cap on activation rows held in memory at once.
# TEMP_DIR: where calibration sessions spill feature batches.
ENV MAX_ACTIVATION_ROWS=1024 \
    TEMP_DIR=/data/tmp

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
