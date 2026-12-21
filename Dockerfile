FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/workspace/cache \
    PYTHONPATH=/app/src \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    TRAIN_CONFIG=config/train.yaml

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        python3-dev \
        ffmpeg \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install "poetry==2.2.1"

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY train.py generate.py ./
COPY girl_project_crop_512x512.jpg times_square_512_square.jpg waterfall_512_square.jpg ./
COPY docker/entrypoint.sh /entrypoint.sh
COPY cleanup_after_3_months.sh /cleanup_after_3_months.sh

RUN poetry config virtualenvs.create false \
    && poetry install --only main --no-interaction --no-ansi \
    && chmod +x /entrypoint.sh /cleanup_after_3_months.sh \
    && mkdir -p /app/workspace

VOLUME ["/app/workspace"]

ENTRYPOINT ["/entrypoint.sh"]
