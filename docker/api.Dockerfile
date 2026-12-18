# API service: FastAPI + TF-IDF + compressed transformer (ONNX). No PyTorch, so it fits in 512 MB of RAM.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    ONNX_THREADS=1 \
    MAX_LOADED_MB=400 \
    SYNC_INTERVAL=300 \
    PORT=8000
WORKDIR /app

COPY requirements/api.txt requirements.txt
RUN pip install -r requirements.txt

# Only what answers requests: no training code, no dataset.
COPY src/api.py src/checks.py src/models.py src/

# The app user owns /app: the running API adds the new model versions to /app/models.
RUN useradd --create-home --uid 1000 app && chown app /app
USER app

# The models are put in the image at build time (faster cold start), from the Hugging Face Hub.
# Versions released later are downloaded by the running API (SYNC_INTERVAL), without a new build.
# Empty MODEL_REPO: nothing downloaded, mount the models in /app/models instead (local test).
ARG MODEL_REPO=Jiro-science/stackoverflow-tagger
ENV MODEL_REPO=$MODEL_REPO
RUN python -c "import sys; sys.path.insert(0, 'src'); import models; models.download_models()"

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api:app --app-dir src --host 0.0.0.0 --port ${PORT}"]
