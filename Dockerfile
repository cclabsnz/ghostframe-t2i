FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    TRANSFORMERS_CACHE=/root/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Upgrade torch to 2.6 for FLUX compatibility
RUN pip install --no-cache-dir --upgrade \
    torch==2.6.0 \
    torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-bake FLUX weights if HF_TOKEN provided at build time
ARG HF_TOKEN=""
RUN if [ -n "$HF_TOKEN" ]; then \
      python -c " \
from huggingface_hub import snapshot_download; \
snapshot_download('black-forest-labs/FLUX.1-dev', token='${HF_TOKEN}', ignore_patterns=['*.msgpack', '*.h5'])" ; \
    fi

COPY handler.py .

CMD ["python", "-u", "handler.py"]
