# Build on the destination CPU architecture (linux/amd64 or linux/arm64).
FROM nvidia/cuda:12.9.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-venv git build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-inference.txt install_inference.sh check_install.py runtime_defaults.py /app/
COPY attention_backend.py kernels.py decode_*.py gdn_*.py spec_sampler_*.py /app/
ARG MAX_JOBS=4
RUN --mount=type=cache,target=/root/.cache/pip \
    MAX_JOBS=$MAX_JOBS CUDA_HOME=/usr/local/cuda bash install_inference.sh
COPY infer.py server.py reasoning_sliding.py cpu_layout.py prefill_graph.py inplace_sliding.py sliding_kernels.py /app/
COPY prompts_genshin_v4.txt draft_vocab.json start.sh INSTALL.md /app/
ENV PATH=/app/.venv/bin:$PATH
EXPOSE 8000
ENTRYPOINT ["/app/start.sh"]
