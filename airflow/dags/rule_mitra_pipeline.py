"""
Rule-Mitra MLOps Pipeline — Airflow DAG
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Full automated pipeline that runs monthly:
  1. sync_from_s3       → Download latest intents + documents from S3
  2. preprocess_data    → Run data pipeline (tokenize, stem, BoW)
  3. train_model        → Train PyTorch intent classifier (MLflow tracked)
  4. rebuild_embeddings → Rebuild FAISS vector store for RAG
  5. upload_to_s3       → Upload trained model + vector store to S3
  6. health_check       → Verify API is healthy after pipeline completion

Schedule: @monthly (1st of every month at midnight UTC)
"""

import os
import sys
import json
import logging
import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago

# ─── Default DAG arguments ───────────────────────────────────────────────────

default_args = {
    "owner": "rule-mitra",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
}

# ─── Logger ───────────────────────────────────────────────────────────────────

logger = logging.getLogger("rule_mitra_pipeline")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Task Functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def sync_from_s3(**context):
    """Download latest intents.json + policy documents from S3."""
    from src.s3_client import download_intents, download_documents

    logger.info("=" * 60)
    logger.info("STEP 1: Syncing data from S3")
    logger.info("=" * 60)

    # Download intents
    intents_ok = download_intents()
    logger.info(f"Intents download: {'SUCCESS' if intents_ok else 'FAILED'}")

    # Download documents
    doc_count = download_documents()
    logger.info(f"Documents downloaded: {doc_count}")

    # Push results to XCom for downstream tasks
    result = {
        "intents_downloaded": intents_ok,
        "documents_downloaded": doc_count,
        "timestamp": datetime.utcnow().isoformat(),
    }
    context["ti"].xcom_push(key="s3_sync_result", value=result)

    if not intents_ok:
        raise Exception("Failed to download intents.json from S3")

    logger.info("S3 sync completed successfully")
    return result


def preprocess_data(**context):
    """Run the data pipeline: tokenize, stem, build BoW vectors."""
    from src.data_pipeline import run_pipeline

    logger.info("=" * 60)
    logger.info("STEP 2: Preprocessing data")
    logger.info("=" * 60)

    stats = run_pipeline(
        intents_path=os.getenv("INTENTS_PATH", "data/intents.json"),
        output_path=os.getenv("PROCESSED_DATA_PATH", "data/processed_data.pkl"),
    )

    logger.info(f"Preprocessing stats: {json.dumps(stats, default=str)}")
    context["ti"].xcom_push(key="preprocess_stats", value=stats)

    return stats


def train_model(**context):
    """Train the PyTorch intent classification model with MLflow tracking."""
    from src.train import train

    logger.info("=" * 60)
    logger.info("STEP 3: Training model")
    logger.info("=" * 60)

    start_time = time.time()
    run_id, accuracy = train()
    duration = round(time.time() - start_time, 2)

    result = {
        "mlflow_run_id": run_id,
        "accuracy": accuracy,
        "training_duration_seconds": duration,
        "timestamp": datetime.utcnow().isoformat(),
    }

    logger.info(f"Training result: {json.dumps(result)}")
    context["ti"].xcom_push(key="training_result", value=result)

    if accuracy < 50.0:
        raise Exception(f"Model accuracy too low: {accuracy}%. Minimum threshold: 50%.")

    return result


def rebuild_embeddings(**context):
    """Rebuild the FAISS vector store for RAG from all documents."""
    from src.rag.rag_engine import RAGEngine

    logger.info("=" * 60)
    logger.info("STEP 4: Rebuilding embeddings / vector store")
    logger.info("=" * 60)

    start_time = time.time()
    engine = RAGEngine()
    success = engine.initialize(force_rebuild=True)
    duration = round(time.time() - start_time, 2)

    if not success:
        raise Exception("Failed to rebuild FAISS vector store")

    stats = engine.stats
    result = {
        "vector_count": stats["vector_count"],
        "document_count": stats["document_count"],
        "rebuild_duration_seconds": duration,
        "timestamp": datetime.utcnow().isoformat(),
    }

    logger.info(f"Embedding rebuild result: {json.dumps(result)}")
    context["ti"].xcom_push(key="embedding_result", value=result)

    # Verify with a test search
    test_results = engine.search_only("Gujarat government scheme", top_k=3)
    logger.info(f"Test search returned {len(test_results)} results")

    return result


def upload_to_s3(**context):
    """Upload trained model + artifacts back to S3."""
    from src.s3_client import upload_model, upload_file

    logger.info("=" * 60)
    logger.info("STEP 5: Uploading artifacts to S3")
    logger.info("=" * 60)

    # Upload trained model
    model_ok = upload_model()
    logger.info(f"Model upload: {'SUCCESS' if model_ok else 'FAILED'}")

    # Upload processed data
    processed_ok = upload_file(
        "data/processed_data.pkl",
        "data/processed_data.pkl"
    )
    logger.info(f"Processed data upload: {'SUCCESS' if processed_ok else 'FAILED'}")

    # Upload vector store files
    vector_store_path = os.getenv("VECTOR_STORE_PATH", "data/vector_store")
    vs_index_ok = False
    vs_meta_ok = False

    index_path = os.path.join(vector_store_path, "faiss.index")
    meta_path = os.path.join(vector_store_path, "metadata.json")

    if os.path.exists(index_path):
        vs_index_ok = upload_file(index_path, "vector_store/faiss.index")
    if os.path.exists(meta_path):
        vs_meta_ok = upload_file(meta_path, "vector_store/metadata.json")

    logger.info(f"Vector store index upload: {'SUCCESS' if vs_index_ok else 'FAILED'}")
    logger.info(f"Vector store metadata upload: {'SUCCESS' if vs_meta_ok else 'FAILED'}")

    result = {
        "model_uploaded": model_ok,
        "processed_data_uploaded": processed_ok,
        "vector_store_index_uploaded": vs_index_ok,
        "vector_store_meta_uploaded": vs_meta_ok,
        "timestamp": datetime.utcnow().isoformat(),
    }

    context["ti"].xcom_push(key="upload_result", value=result)
    return result


def health_check(**context):
    """Verify the API is healthy after pipeline completion."""
    import urllib.request

    logger.info("=" * 60)
    logger.info("STEP 6: Health check")
    logger.info("=" * 60)

    api_url = os.getenv("API_HEALTH_URL", "http://rule-mitra-api:8000/health")

    try:
        req = urllib.request.Request(api_url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            logger.info(f"Health check response: {json.dumps(data)}")

            if data.get("status") != "healthy":
                logger.warning("API reports unhealthy status")
            else:
                logger.info("API is healthy!")

            context["ti"].xcom_push(key="health_check", value=data)
            return data

    except Exception as e:
        logger.warning(f"Health check failed (API may not be running): {e}")
        return {"status": "unreachable", "error": str(e)}


def log_pipeline_summary(**context):
    """Log a summary of the entire pipeline run."""
    ti = context["ti"]

    logger.info("=" * 60)
    logger.info("PIPELINE SUMMARY")
    logger.info("=" * 60)

    s3_sync = ti.xcom_pull(key="s3_sync_result", task_ids="sync_from_s3") or {}
    preprocess = ti.xcom_pull(key="preprocess_stats", task_ids="preprocess_data") or {}
    training = ti.xcom_pull(key="training_result", task_ids="train_model") or {}
    embedding = ti.xcom_pull(key="embedding_result", task_ids="rebuild_embeddings") or {}
    upload = ti.xcom_pull(key="upload_result", task_ids="upload_to_s3") or {}
    health = ti.xcom_pull(key="health_check", task_ids="health_check") or {}

    summary = {
        "pipeline_run": context["run_id"],
        "execution_date": str(context["execution_date"]),
        "s3_sync": s3_sync,
        "preprocessing": preprocess,
        "training": training,
        "embedding": embedding,
        "upload": upload,
        "health_check": health,
    }

    logger.info(f"\n{json.dumps(summary, indent=2, default=str)}")
    return summary


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DAG Definition
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with DAG(
    dag_id="rule_mitra_monthly_pipeline",
    default_args=default_args,
    description="Monthly pipeline: S3 → Preprocess → Train → Embed → Upload → Health Check",
    schedule_interval="@monthly",
    start_date=days_ago(1),
    catchup=False,
    tags=["rule-mitra", "mlops", "rag", "training"],
    doc_md=__doc__,
) as dag:

    t_sync = PythonOperator(
        task_id="sync_from_s3",
        python_callable=sync_from_s3,
        doc_md="Download intents.json and policy documents from AWS S3",
    )

    t_preprocess = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
        doc_md="Run NLP pipeline: tokenize → stem → BoW vectorization",
    )

    t_train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
        doc_md="Train PyTorch intent classifier model with MLflow tracking",
    )

    t_embed = PythonOperator(
        task_id="rebuild_embeddings",
        python_callable=rebuild_embeddings,
        doc_md="Rebuild FAISS vector store for RAG from all documents",
    )

    t_upload = PythonOperator(
        task_id="upload_to_s3",
        python_callable=upload_to_s3,
        doc_md="Upload trained model + vector store + artifacts to S3",
    )

    t_health = PythonOperator(
        task_id="health_check",
        python_callable=health_check,
        doc_md="Verify API health after pipeline completion",
    )

    t_summary = PythonOperator(
        task_id="pipeline_summary",
        python_callable=log_pipeline_summary,
        trigger_rule="all_done",
        doc_md="Log a final summary of all pipeline stages",
    )

    # ── DAG Flow ──────────────────────────────────────────────────────────────
    #
    #  sync_from_s3 → preprocess_data → train_model ─┐
    #                                                  ├→ upload_to_s3 → health_check → summary
    #                 preprocess_data → rebuild_embeddings ─┘
    #

    t_sync >> t_preprocess
    t_preprocess >> t_train
    t_preprocess >> t_embed
    [t_train, t_embed] >> t_upload >> t_health >> t_summary
