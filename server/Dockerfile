FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy ARC-AGI data
COPY ARC-AGI/data/ ./ARC-AGI/data/

# Copy environment package
COPY arc_collab_env/ ./arc_collab_env/

# Install dependencies
RUN pip install --no-cache-dir "openenv-core[core]>=0.2.1" && \
    pip install --no-cache-dir ./arc_collab_env/

ENV PYTHONUNBUFFERED=1
ENV ENABLE_WEB_INTERFACE=true
ENV ARC_DATA_DIR=/app/ARC-AGI/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "arc_collab_env.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
