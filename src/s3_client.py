"""
AWS S3 Client for Rule-Mitra
Handles: uploading/downloading intents, models, and policy documents from S3.
Uses credentials from .env (only for S3 operations).
"""

import os
import json
import logging
from pathlib import Path

import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def get_s3_client():
    """Create and return an S3 client using .env credentials."""
    try:
        client = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_DEFAULT_REGION", "ap-south-1"),
        )
        return client
    except NoCredentialsError:
        logger.error("AWS credentials not found in .env")
        raise


def upload_file(local_path: str, s3_key: str, bucket: str = None) -> bool:
    """Upload a local file to S3."""
    bucket = bucket or os.getenv("S3_BUCKET_NAME", "rule-mitra-data")
    try:
        s3 = get_s3_client()
        s3.upload_file(local_path, bucket, s3_key)
        logger.info(f"Uploaded {local_path} → s3://{bucket}/{s3_key}")
        return True
    except ClientError as e:
        logger.error(f"S3 upload failed: {e}")
        return False


def download_file(s3_key: str, local_path: str, bucket: str = None) -> bool:
    """Download a file from S3 to local path."""
    bucket = bucket or os.getenv("S3_BUCKET_NAME", "rule-mitra-data")
    try:
        s3 = get_s3_client()
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        s3.download_file(bucket, s3_key, local_path)
        logger.info(f"Downloaded s3://{bucket}/{s3_key} → {local_path}")
        return True
    except ClientError as e:
        logger.error(f"S3 download failed: {e}")
        return False


def list_documents(prefix: str = None, bucket: str = None) -> list[str]:
    """List all document keys under a prefix in S3."""
    bucket = bucket or os.getenv("S3_BUCKET_NAME", "rule-mitra-data")
    prefix = prefix or os.getenv("S3_DOCS_PREFIX", "documents/")
    try:
        s3 = get_s3_client()
        response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        keys = [
            obj["Key"]
            for obj in response.get("Contents", [])
            if not obj["Key"].endswith("/")
        ]
        logger.info(f"Found {len(keys)} documents in s3://{bucket}/{prefix}")
        return keys
    except ClientError as e:
        logger.error(f"S3 list failed: {e}")
        return []


def upload_intents(intents_path: str = "data/intents.json") -> bool:
    """Upload intents.json to S3."""
    s3_key = os.getenv("S3_INTENTS_KEY", "data/intents.json")
    return upload_file(intents_path, s3_key)


def download_intents(local_path: str = "data/intents.json") -> bool:
    """Download intents.json from S3."""
    s3_key = os.getenv("S3_INTENTS_KEY", "data/intents.json")
    return download_file(s3_key, local_path)


def upload_model(model_path: str = "data/rule_mitra_model.pth") -> bool:
    """Upload trained model to S3."""
    s3_key = os.getenv("S3_MODEL_KEY", "models/rule_mitra_model.pth")
    return upload_file(model_path, s3_key)


def download_model(local_path: str = "data/rule_mitra_model.pth") -> bool:
    """Download trained model from S3."""
    s3_key = os.getenv("S3_MODEL_KEY", "models/rule_mitra_model.pth")
    return download_file(s3_key, local_path)


def upload_documents(docs_dir: str = "data/documents") -> int:
    """Upload all documents from local folder to S3."""
    prefix = os.getenv("S3_DOCS_PREFIX", "documents/")
    count = 0
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        logger.warning(f"Documents directory not found: {docs_dir}")
        return 0

    for doc_file in docs_path.rglob("*"):
        if doc_file.is_file() and doc_file.suffix in (".txt", ".md", ".json"):
            s3_key = f"{prefix}{doc_file.relative_to(docs_path)}"
            if upload_file(str(doc_file), s3_key):
                count += 1
    logger.info(f"Uploaded {count} documents to S3")
    return count


def download_documents(local_dir: str = "data/documents") -> int:
    """Download all documents from S3 to local folder."""
    keys = list_documents()
    count = 0
    for key in keys:
        filename = key.split("/")[-1]
        local_path = os.path.join(local_dir, filename)
        if download_file(key, local_path):
            count += 1
    logger.info(f"Downloaded {count} documents from S3")
    return count


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=== S3 Client Test ===")

    # Test listing
    docs = list_documents()
    print(f"Documents in S3: {docs}")

    # Upload local documents if they exist
    count = upload_documents()
    print(f"Uploaded {count} documents")
