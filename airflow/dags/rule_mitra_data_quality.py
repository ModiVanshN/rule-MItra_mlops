"""
Rule-Mitra Data Quality & Monitoring DAG
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Runs weekly to validate data quality and system health:
  1. validate_s3_data    → Check S3 bucket for expected data files
  2. validate_intents    → Validate intents.json schema + patterns
  3. validate_model      → Load model and run test predictions
  4. validate_rag        → Test RAG vector store + embedding quality
  5. api_smoke_test      → Send test queries to the API endpoints
  6. generate_report     → Build a quality report and store it

Schedule: Every Sunday at 06:00 UTC
"""

import os
import json
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

default_args = {
    "owner": "rule-mitra",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=3),
}

logger = logging.getLogger("rule_mitra_quality")


def validate_s3_data(**context):
    """Check that all expected files exist in S3."""
    from src.s3_client import get_s3_client, list_documents

    logger.info("Validating S3 data...")

    required_keys = [
        os.getenv("S3_INTENTS_KEY", "data/intents.json"),
        os.getenv("S3_MODEL_KEY", "models/rule_mitra_model.pth"),
    ]

    s3 = get_s3_client()
    bucket = os.getenv("S3_BUCKET_NAME", "rule-mitra-data")
    issues = []

    for key in required_keys:
        try:
            s3.head_object(Bucket=bucket, Key=key)
            logger.info(f"  ✓ {key} exists")
        except Exception:
            issues.append(f"Missing: s3://{bucket}/{key}")
            logger.error(f"  ✗ {key} MISSING")

    # Check documents
    docs = list_documents()
    if len(docs) == 0:
        issues.append("No documents found in S3 documents/ prefix")

    result = {
        "valid": len(issues) == 0,
        "document_count": len(docs),
        "issues": issues,
    }
    context["ti"].xcom_push(key="s3_validation", value=result)
    return result


def validate_intents(**context):
    """Validate intents.json structure and patterns."""
    intents_path = os.getenv("INTENTS_PATH", "data/intents.json")
    issues = []

    if not os.path.exists(intents_path):
        issues.append(f"intents.json not found at {intents_path}")
        result = {"valid": False, "issues": issues}
        context["ti"].xcom_push(key="intents_validation", value=result)
        return result

    with open(intents_path, "r") as f:
        data = json.load(f)

    if "intents" not in data:
        issues.append("Missing 'intents' key in JSON")
    else:
        intents = data["intents"]
        logger.info(f"Found {len(intents)} intent categories")

        for intent in intents:
            tag = intent.get("tag", "UNKNOWN")
            patterns = intent.get("patterns", [])
            responses = intent.get("responses", [])

            if len(patterns) == 0:
                issues.append(f"Intent '{tag}' has no patterns")
            if len(responses) == 0:
                issues.append(f"Intent '{tag}' has no responses")
            if len(patterns) < 3:
                logger.warning(f"Intent '{tag}' has only {len(patterns)} patterns (recommend 3+)")

    result = {
        "valid": len(issues) == 0,
        "intent_count": len(data.get("intents", [])),
        "total_patterns": sum(len(i.get("patterns", [])) for i in data.get("intents", [])),
        "issues": issues,
    }
    context["ti"].xcom_push(key="intents_validation", value=result)
    logger.info(f"Intents validation: {'PASS' if result['valid'] else 'FAIL'}")
    return result


def validate_model(**context):
    """Test the trained model with sample predictions."""
    import torch

    model_path = os.getenv("MODEL_PATH", "data/rule_mitra_model.pth")
    issues = []

    if not os.path.exists(model_path):
        issues.append(f"Model not found at {model_path}")
        result = {"valid": False, "issues": issues}
        context["ti"].xcom_push(key="model_validation", value=result)
        return result

    try:
        from src.predict import load_model, predict

        model, vocab, tags = load_model(model_path)
        logger.info(f"Model loaded: vocab={len(vocab)}, tags={len(tags)}")

        # Load intents for predictions
        intents_path = os.getenv("INTENTS_PATH", "data/intents.json")
        with open(intents_path) as f:
            intents = json.load(f)

        # Test predictions
        test_queries = [
            "What is Vahli Dikri scheme?",
            "How to apply for farmer insurance?",
            "Hello",
        ]

        predictions = []
        for query in test_queries:
            result = predict(query, model, vocab, tags, intents)
            predictions.append({
                "query": query,
                "tag": result["tag"],
                "confidence": result["confidence"],
            })
            logger.info(f"  Test: '{query}' → {result['tag']} ({result['confidence']:.2f})")

        # Check if at least one prediction has high confidence
        high_conf = [p for p in predictions if p["confidence"] > 0.5]
        if len(high_conf) == 0:
            issues.append("All test predictions have low confidence (<0.5)")

    except Exception as e:
        issues.append(f"Model validation error: {str(e)}")

    result = {
        "valid": len(issues) == 0,
        "predictions": predictions if "predictions" in dir() else [],
        "issues": issues,
    }
    context["ti"].xcom_push(key="model_validation", value=result)
    return result


def validate_rag(**context):
    """Test the RAG vector store quality."""
    issues = []

    try:
        from src.rag.rag_engine import RAGEngine

        engine = RAGEngine()
        loaded = engine.initialize(force_rebuild=False)

        if not loaded:
            issues.append("RAG engine failed to initialize")
        else:
            stats = engine.stats
            logger.info(f"RAG stats: {json.dumps(stats, default=str)}")

            if stats["vector_count"] == 0:
                issues.append("Vector store is empty (0 vectors)")

            # Test search
            test_results = engine.search_only("Gujarat government scheme", top_k=3)
            if len(test_results) == 0:
                issues.append("RAG search returned no results for test query")
            else:
                logger.info(f"RAG test search: {len(test_results)} results, "
                           f"top score: {test_results[0]['score']:.4f}")

    except Exception as e:
        issues.append(f"RAG validation error: {str(e)}")

    result = {
        "valid": len(issues) == 0,
        "issues": issues,
    }
    context["ti"].xcom_push(key="rag_validation", value=result)
    return result


def api_smoke_test(**context):
    """Send test requests to the API."""
    import urllib.request

    api_base = os.getenv("API_BASE_URL", "http://rule-mitra-api:8000")
    results = []
    issues = []

    # Test health endpoint
    try:
        req = urllib.request.Request(f"{api_base}/health")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            results.append({"endpoint": "/health", "status": "ok", "data": data})
    except Exception as e:
        issues.append(f"/health endpoint failed: {e}")
        results.append({"endpoint": "/health", "status": "failed", "error": str(e)})

    # Test chat endpoint
    try:
        payload = json.dumps({"message": "Hello"}).encode()
        req = urllib.request.Request(
            f"{api_base}/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
            results.append({"endpoint": "/chat", "status": "ok", "tag": data.get("tag")})
    except Exception as e:
        issues.append(f"/chat endpoint failed: {e}")
        results.append({"endpoint": "/chat", "status": "failed", "error": str(e)})

    result = {
        "valid": len(issues) == 0,
        "endpoints_tested": len(results),
        "results": results,
        "issues": issues,
    }
    context["ti"].xcom_push(key="api_smoke_test", value=result)
    return result


def generate_report(**context):
    """Generate a quality report from all validation results."""
    ti = context["ti"]

    report = {
        "report_date": datetime.utcnow().isoformat(),
        "execution_date": str(context["execution_date"]),
        "checks": {
            "s3_data": ti.xcom_pull(key="s3_validation", task_ids="validate_s3_data") or {},
            "intents": ti.xcom_pull(key="intents_validation", task_ids="validate_intents") or {},
            "model": ti.xcom_pull(key="model_validation", task_ids="validate_model") or {},
            "rag": ti.xcom_pull(key="rag_validation", task_ids="validate_rag") or {},
            "api": ti.xcom_pull(key="api_smoke_test", task_ids="api_smoke_test") or {},
        },
    }

    # Overall status
    all_valid = all(
        check.get("valid", False)
        for check in report["checks"].values()
        if check  # skip empty results
    )
    report["overall_status"] = "PASS" if all_valid else "FAIL"

    # Save report
    os.makedirs("data/reports", exist_ok=True)
    report_path = f"data/reports/quality_report_{datetime.utcnow().strftime('%Y%m%d')}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"\n{'=' * 60}")
    logger.info(f"QUALITY REPORT — {report['overall_status']}")
    logger.info(f"{'=' * 60}")
    logger.info(json.dumps(report, indent=2, default=str))

    return report


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DAG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with DAG(
    dag_id="rule_mitra_data_quality",
    default_args=default_args,
    description="Weekly data quality validation and system health monitoring",
    schedule_interval="0 6 * * 0",  # Sunday 06:00 UTC
    start_date=days_ago(1),
    catchup=False,
    tags=["rule-mitra", "quality", "monitoring"],
    doc_md=__doc__,
) as dag:

    t_s3 = PythonOperator(task_id="validate_s3_data", python_callable=validate_s3_data)
    t_intents = PythonOperator(task_id="validate_intents", python_callable=validate_intents)
    t_model = PythonOperator(task_id="validate_model", python_callable=validate_model)
    t_rag = PythonOperator(task_id="validate_rag", python_callable=validate_rag)
    t_api = PythonOperator(task_id="api_smoke_test", python_callable=api_smoke_test)
    t_report = PythonOperator(
        task_id="generate_report",
        python_callable=generate_report,
        trigger_rule="all_done",
    )

    # Run validations in parallel, then generate report
    [t_s3, t_intents, t_model, t_rag, t_api] >> t_report
