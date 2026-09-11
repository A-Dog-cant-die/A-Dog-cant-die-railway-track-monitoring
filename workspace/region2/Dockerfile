FROM python:3.10-slim

WORKDIR /app

# System dependencies for h5py + scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc gfortran \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Project source
COPY src/ ./src/
COPY configs/ ./configs/
COPY data_processed/ ./data_processed/

# Data volumes (mount raw data at runtime)
# docker run -v /path/to/DR-Train:/app/data_raw ...

ENV PYTHONUNBUFFERED=1

# Default: run spatial alignment preprocessing
CMD ["python", "src/data_prep.py"]
