# --- Stage 1: Base & Julia Installation ---
FROM python:3.11-slim AS base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app/src" \
    JULIA_PATH="/usr/local/julia" \
    PATH="/usr/local/julia/bin:${PATH}"

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Julia (Required for PySR)
ARG JULIA_VERSION=1.10.2
RUN mkdir -p "$JULIA_PATH" \
    && curl -fL "https://julialang-s3.julialang.org/bin/linux/x64/${JULIA_VERSION%.*}/julia-${JULIA_VERSION}-linux-x86_64.tar.gz" | tar -xzC "$JULIA_PATH" --strip-components=1

# --- Stage 2: Python Dependencies ---
WORKDIR /app

# Install Python dependencies separately to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# --- Stage 3: Project Setup ---
# Copy the rest of the application
COPY . .

# Install the project in editable mode
RUN pip install --no-cache-dir -e .

# Create a non-root user for security and set permissions
RUN useradd -m emluser && chown -R emluser:emluser /app

# Switch to the non-root user
USER emluser

# Pre-install PySR's Julia dependencies to speed up runtime (installed to emluser's home)
ENV JULIA_DEPOT_PATH="/home/emluser/.julia"
RUN python3 -c "import pysr; pysr.install()"

# Default command: Run a test using the template config to verify installation
CMD ["python3", "-m", "eml_head.cli", "run", "--config", "configs/template.yaml"]
