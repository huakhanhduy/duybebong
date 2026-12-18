FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EX01_CLOUD_MODE=1 \
    EX01_USE_ONNX=1 \
    EX01_ANNOUNCE_CLOUD_MQTT=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# Cai ffmpeg de giai ma .mp3 tra loi -> PCM16 16kHz cho loa MAX98357A
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Chi copy ma nguon backend suy luan + tai nguyen Web/Chibi/ONNX (~25 MB, khong copy dataset/PyTorch)
COPY ai_voice/__init__.py ai_voice/audio_features.py ai_voice/model.py ai_voice/synonyms.py ai_voice/server.py ./ai_voice/
COPY web/ ./web/

# Tao thu muc luu tam anh tuy chinh va lich hen gio
RUN mkdir -p /app/ai_voice/custom_display && echo "[]" > /app/ai_voice/timers.json

EXPOSE 8186

# BAT BUOC --workers 1 --threads 8 de dung chung cache PCM16 loa & giu RAM < 200MB tren Render Free 512MB!
CMD ["sh", "-c", "gunicorn --chdir /app/ai_voice --bind 0.0.0.0:${PORT:-8186} --workers 1 --threads 8 --timeout 60 --access-logfile - server:app"]
