# Interface service: Streamlit only, it calls the API at API_URL.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501 \
    API_URL=http://localhost:8000
WORKDIR /app

COPY requirements/ui.txt requirements.txt
RUN pip install -r requirements.txt

COPY .streamlit .streamlit
COPY src/ui.py src/

RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8501
CMD ["sh", "-c", "exec streamlit run src/ui.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true"]
