# Minimal CPU image for building/running the Braille Infinity Tokens pipeline
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential \
 && rm -rf /var/lib/apt/lists/*

# Optional: install Ollama CLI (client). Running the Ollama server in-container is optional.
# You can connect to a host Ollama daemon via OLLAMA_HOST or run it separately.
RUN curl -fsSL https://ollama.com/install.sh | bash || true

WORKDIR /app

# Copy code
COPY . /app

# Create venv and install deps (numpy required; optional adds torch/transformers/datasets/triton)
RUN pip install -U pip \
 && pip install -r requirements.txt \
 && if [ -f requirements-optional.txt ]; then pip install -r requirements-optional.txt || true; fi \
 && true

# Prepare output directory and scripts
RUN mkdir -p /out /app/scripts \
 && chmod +x /app/scripts/run_swarm.sh || true

# Use system Python and pip in container

# Default command prints help. Use scripts/run_swarm.sh to run the pipeline.
CMD ["bash", "-lc", "echo 'Container ready. Run: bash scripts/run_swarm.sh' && bash"]
