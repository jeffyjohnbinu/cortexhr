# CortexHR: one image, one process group (the API and the mock HR service it talks to), any container host.
#   docker build -t cortexhr .
#   docker run -p 8000:8000 -e CORTEXHR_API_KEY=choose-a-long-random-secret cortexhr
# The API key is NEVER baked into the image: give it to the container as an environment variable (a secret on your host).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 CORTEXHR_REQUIRE_KEY=1

# lightgbm needs the OpenMP runtime, which the slim image does not include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY . .
RUN useradd --create-home app && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/v1/health' % os.environ.get('PORT', '8000'), timeout=4)"

# serve.py starts the mock HR service (loopback only) and the API (0.0.0.0:$PORT); it refuses to start without CORTEXHR_API_KEY
CMD ["python", "serve.py"]
