# API service: FastAPI + TF-IDF + compressed transformer (ONNX). No PyTorch, so it fits in 512 MB of RAM.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    ONNX_THREADS=1 \
    PORT=8000
WORKDIR /app

COPY requirements/api.txt requirements.txt
RUN pip install -r requirements.txt

COPY src/api.py src/models.py src/tagging.py src/

# The models are put in the image at build time (faster cold start), from the Hugging Face Hub.
# Empty MODEL_REPO: nothing downloaded, mount the models in /app/models instead (local test).
ARG MODEL_REPO=Jiro-science/stackoverflow-tagger
RUN MODEL_REPO="$MODEL_REPO" python -c "import sys; sys.path.insert(0, 'src'); import models; models.download_models()"

RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api:app --app-dir src --host 0.0.0.0 --port ${PORT}"]
