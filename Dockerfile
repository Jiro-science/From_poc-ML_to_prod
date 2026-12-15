# Image for Hugging Face Spaces (Docker SDK): API (internal, :8000) + Streamlit interface (public, :7860)
FROM python:3.12-slim

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    UI_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false \
    STREAMLIT_SERVER_ENABLE_CORS=false
WORKDIR /home/user/app

# CPU-only PyTorch (much smaller than the default CUDA build), then the rest
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user run.py .
COPY --chown=user .streamlit .streamlit
COPY --chown=user src/*.py src/
USER user

# Models: put in models/ at startup from the Hub repo named by MODEL_REPO (Space variable)
EXPOSE 7860
CMD ["python", "run.py", "--no-browser"]
