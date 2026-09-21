FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 forecaster
WORKDIR /app

COPY setup_env/requirements.lock.txt setup_env/requirements.lock.txt
RUN pip install --upgrade pip \
    && pip install -r setup_env/requirements.lock.txt

COPY pyproject.toml README.md LICENSE main.py ./
COPY tsre ./tsre
COPY configs ./configs
COPY assets/theoretical ./assets/theoretical
RUN pip install --no-deps -e . \
    && chown -R forecaster:forecaster /app

USER forecaster
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
