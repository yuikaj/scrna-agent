# Two targets, because the agent's code and the answers must not share a filesystem.
#
#   runner  the scientific Python stack and a small launcher. The agent's code runs
#           in containers made from this. Nothing from the repository is in it.
#   env     the same stack plus the task definitions, the grader and the HTTP API.
#
#   docker build -f docker/Dockerfile --target runner -t scrna-agent-runner .
#   docker build -f docker/Dockerfile --target env    -t scrna-agent-env .
#
# The datasets are in neither. Base images are pinned by digest, packages by hash.

FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS runner
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY docker/requirements-runner.txt /tmp/requirements.txt
RUN pip install --require-hashes --only-binary :all: -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt
COPY docker/runner.py /opt/runner.py
# /work is a tmpfs at run time. Home, caches and temporary files all go there,
# because the rest of the filesystem is read-only.
ENV HOME=/work TMPDIR=/work MPLBACKEND=Agg NUMBA_CACHE_DIR=/work/.numba SCAGENT_DATA_ROOT=/data \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
RUN mkdir -p /work /data && chown 65532:65532 /work
USER 65532:65532
WORKDIR /work
ENTRYPOINT ["python", "-I", "/opt/runner.py"]

FROM docker:28-cli@sha256:625d9431a9f54c5a2bc90f24f0e1c3d55b1349fd857dd85035f98c2c9acbdd4d AS docker-cli

FROM runner AS env
USER root
COPY docker/requirements-env.txt /tmp/requirements.txt
RUN pip install --require-hashes --only-binary :all: -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
ENV HOME=/root TMPDIR=/tmp NUMBA_CACHE_DIR=/tmp/numba SCAGENT_DATA_ROOT= SCAGENT_DATA_DIR=/data
WORKDIR /app
COPY scagent/ scagent/
COPY scripts/ scripts/
COPY tests/ tests/
COPY data/schema/ data/schema/
COPY reports/split.json reports/split.json
EXPOSE 8000
ENTRYPOINT []
CMD ["uvicorn", "--factory", "scagent.api:from_environment", "--host", "0.0.0.0", "--port", "8000"]
