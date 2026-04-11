# Rule-Mitra Airflow Image
# Extends Apache Airflow with project dependencies
FROM apache/airflow:2.9.1-python3.11

USER root

# System dependencies for PyTorch, FAISS, etc.
RUN apt-get update && apt-get install -y \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Install project dependencies
COPY requirements-airflow.txt /tmp/requirements-airflow.txt
RUN pip install --no-cache-dir -r /tmp/requirements-airflow.txt
