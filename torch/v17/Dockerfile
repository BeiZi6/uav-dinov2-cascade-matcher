# syntax=docker/dockerfile:1
FROM python:3.11-slim
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONDONTWRITEBYTECODE=1 XFORMERS_DISABLED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN --mount=type=bind,from=wheels,target=/tmp/wheels \
    pip install --no-cache-dir --no-index --find-links /tmp/wheels --no-deps /tmp/wheels/*.whl \
 && cd /usr/local/lib/python3.11/site-packages \
 && rm -rf torch/include torch/share torch/test torch/lib/*.a caffe2 \
 && find /usr/local/lib/python3.11 -name "__pycache__" -type d -prune -exec rm -rf {} +
WORKDIR /workspace
COPY models /workspace/models
COPY zmatch /workspace/zmatch
COPY run.py /workspace/run.py
CMD ["python", "/workspace/run.py"]
