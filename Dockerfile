# FlexMark API + Gradio demo (CPU). Also usable as a Hugging Face Docker Space.
FROM python:3.11-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/tmp/hf \
    FLEXMARK_WEIGHTS=/models/flexmark.pth \
    PORT=7860

RUN pip install --index-url ${TORCH_INDEX} torch==2.5.1 torchvision==0.20.1
COPY requirements-api.txt /tmp/requirements-api.txt
RUN pip install -r /tmp/requirements-api.txt

# Hugging Face Spaces run the container as uid 1000
RUN useradd -m -u 1000 user && mkdir -p /models && chown user /models
WORKDIR /app
COPY --chown=user flexmark ./flexmark
COPY --chown=user api ./api
COPY --chown=user space ./space
# Optional: bake weights into the image by placing them at models/flexmark.pth
COPY --chown=user models/ /models/
USER user

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health')"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
