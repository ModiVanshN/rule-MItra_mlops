"""
Rule-Mitra FastAPI Server (with RAG Integration)
Endpoints:
  - POST /chat         → Hybrid: Intent classifier + RAG fallback
  - POST /rag/query    → Pure RAG query (retrieval + LLM)
  - POST /rag/search   → Retrieval only (no LLM)
  - POST /rag/ingest   → Rebuild vector store
  - GET  /rag/stats    → RAG engine statistics
  - GET  /health       → Health check
  - GET  /metrics      → Live monitoring metrics
"""

import json
import time
import logging
import os
import pickle
from contextlib import asynccontextmanager
from datetime import datetime

import mlflow
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.predict import load_model, predict

load_dotenv()

# ── Structured JSON logger ──────────────────────────────────────────────────

class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra"):
            log_data.update(record.extra)
        return json.dumps(log_data)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("rule_mitra")
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False

# ── In-memory metrics store ──────────────────────────────────────────────────

metrics_store = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "low_confidence_requests": 0,
    "rag_requests": 0,
    "intent_only_requests": 0,
    "avg_latency_ms": 0.0,
    "latencies": [],
    "tag_counts": {},
    "start_time": datetime.utcnow().isoformat(),
}

# ── Global model state ───────────────────────────────────────────────────────

app_state = {}

MODEL_PATH = os.getenv("MODEL_PATH", "data/rule_mitra_model.pth")
INTENTS_PATH = os.getenv("INTENTS_PATH", "data/intents.json")
RAG_ENABLED = os.getenv("RAG_ENABLED", "true").lower() == "true"

# Confidence threshold — below this, we trigger RAG
RAG_CONFIDENCE_THRESHOLD = 0.75


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and RAG engine on startup, clean up on shutdown."""

    # 1. Load intent classification model
    logger.info("Loading Rule-Mitra intent classification model...")
    try:
        model, vocab, tags = load_model(MODEL_PATH)
        with open(INTENTS_PATH) as f:
            intents = json.load(f)
        app_state["model"] = model
        app_state["vocab"] = vocab
        app_state["tags"] = tags
        app_state["intents"] = intents
        logger.info("Intent model loaded successfully", extra={"vocab_size": len(vocab), "num_tags": len(tags)})
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    # 2. Initialize RAG engine (if enabled)
    if RAG_ENABLED:
        logger.info("Initializing RAG engine...")
        try:
            from src.rag.rag_engine import get_rag_engine
            rag_engine = get_rag_engine()
            rag_engine.initialize()
            app_state["rag_engine"] = rag_engine
            logger.info(
                "RAG engine initialized",
                extra={"rag_stats": rag_engine.stats}
            )
        except Exception as e:
            logger.warning(f"RAG initialization failed (running without RAG): {e}")
            app_state["rag_engine"] = None
    else:
        logger.info("RAG is disabled (RAG_ENABLED=false)")
        app_state["rag_engine"] = None

    yield
    logger.info("Shutting down Rule-Mitra API")


# ── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Rule-Mitra API",
    description="Gujarat Government Policy Chatbot — MLOps + RAG Project",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ──────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str
    tag: str
    confidence: float
    latency_ms: float
    source: str = Field(default="intent", description="'intent' or 'rag'")
    rag_provider: str = Field(default="", description="LLM provider used (if RAG)")

class RAGQueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=10)

class RAGQueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    provider: str
    model: str
    latency_ms: float

class RAGSearchRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)

class RAGSearchResponse(BaseModel):
    results: list[dict]
    query: str
    count: int


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Health check endpoint."""
    rag_engine = app_state.get("rag_engine")
    return {
        "status": "healthy",
        "model_loaded": "model" in app_state,
        "rag_enabled": RAG_ENABLED,
        "rag_ready": rag_engine is not None and rag_engine.is_initialized,
        "rag_vectors": rag_engine.stats["vector_count"] if rag_engine and rag_engine.is_initialized else 0,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Hybrid chat endpoint — Intent Classifier + RAG fallback.

    Flow:
    1. Run intent classification (trained PyTorch model)
    2. If confidence ≥ 0.75 → return intent response (fast path)
    3. If confidence < 0.75 → trigger RAG for detailed answer
    """
    metrics_store["total_requests"] += 1
    start = time.time()

    if "model" not in app_state:
        metrics_store["failed_requests"] += 1
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    if not request.message.strip():
        metrics_store["failed_requests"] += 1
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Step 1: Run intent classification
    try:
        result = predict(
            request.message,
            app_state["model"],
            app_state["vocab"],
            app_state["tags"],
            app_state["intents"],
        )
    except Exception as e:
        metrics_store["failed_requests"] += 1
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

    tag = result["tag"]
    confidence = result["confidence"]
    response_text = result["response"]
    source = "intent"
    rag_provider = ""

    # Step 2: If low confidence and RAG is available, use RAG
    rag_engine = app_state.get("rag_engine")
    if confidence < RAG_CONFIDENCE_THRESHOLD and rag_engine and rag_engine.is_initialized:
        try:
            logger.info(
                f"Low confidence ({confidence:.2f}), triggering RAG",
                extra={"query": request.message, "intent_tag": tag}
            )
            rag_result = rag_engine.query(request.message)
            if rag_result["provider"] != "none":
                response_text = rag_result["answer"]
                source = "rag"
                rag_provider = rag_result["provider"]
                metrics_store["rag_requests"] += 1
        except Exception as e:
            logger.warning(f"RAG fallback failed, using intent response: {e}")
    else:
        metrics_store["intent_only_requests"] += 1

    latency_ms = round((time.time() - start) * 1000, 2)

    # Update metrics
    metrics_store["successful_requests"] += 1
    metrics_store["latencies"].append(latency_ms)
    metrics_store["avg_latency_ms"] = round(
        sum(metrics_store["latencies"]) / len(metrics_store["latencies"]), 2
    )
    metrics_store["tag_counts"][tag] = metrics_store["tag_counts"].get(tag, 0) + 1

    if confidence < 0.60:
        metrics_store["low_confidence_requests"] += 1

    # Structured log every request
    logger.info(
        "chat_request",
        extra={
            "input": request.message,
            "tag": tag,
            "confidence": confidence,
            "source": source,
            "latency_ms": latency_ms,
        },
    )

    # Log to MLflow (optional)
    try:
        with mlflow.start_run(run_name="inference", nested=True):
            mlflow.log_metrics({
                "confidence": confidence,
                "latency_ms": latency_ms,
            })
    except Exception:
        pass  # MLflow logging is optional during serving

    return ChatResponse(
        response=response_text,
        tag=tag,
        confidence=confidence,
        latency_ms=latency_ms,
        source=source,
        rag_provider=rag_provider,
    )


# ── RAG-specific endpoints ──────────────────────────────────────────────────

@app.post("/rag/query", response_model=RAGQueryResponse)
def rag_query(request: RAGQueryRequest):
    """
    Pure RAG query — bypasses intent classification entirely.
    Best for complex, multi-scheme, or comparative questions.
    """
    rag_engine = app_state.get("rag_engine")
    if not rag_engine or not rag_engine.is_initialized:
        raise HTTPException(
            status_code=503,
            detail="RAG engine not available. Set RAG_ENABLED=true in .env"
        )

    result = rag_engine.query(request.question, top_k=request.top_k)
    metrics_store["rag_requests"] += 1

    return RAGQueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        provider=result["provider"],
        model=result["model"],
        latency_ms=result["latency_ms"],
    )


@app.post("/rag/search", response_model=RAGSearchResponse)
def rag_search(request: RAGSearchRequest):
    """
    Retrieval-only search — returns relevant documents without LLM generation.
    Useful for debugging or understanding what documents the RAG engine finds.
    """
    rag_engine = app_state.get("rag_engine")
    if not rag_engine or not rag_engine.is_initialized:
        raise HTTPException(
            status_code=503,
            detail="RAG engine not available"
        )

    results = rag_engine.search_only(request.question, top_k=request.top_k)

    return RAGSearchResponse(
        results=results,
        query=request.question,
        count=len(results),
    )


@app.post("/rag/ingest")
def rag_ingest():
    """Rebuild the RAG vector store from all available documents."""
    rag_engine = app_state.get("rag_engine")
    if rag_engine is None:
        from src.rag.rag_engine import get_rag_engine
        rag_engine = get_rag_engine()
        app_state["rag_engine"] = rag_engine

    success = rag_engine.rebuild()
    if not success:
        raise HTTPException(status_code=500, detail="Failed to rebuild vector store")

    return {
        "status": "success",
        "message": "Vector store rebuilt successfully",
        "stats": rag_engine.stats,
    }


@app.get("/rag/stats")
def rag_stats():
    """Return RAG engine statistics."""
    rag_engine = app_state.get("rag_engine")
    if not rag_engine:
        return {
            "rag_enabled": RAG_ENABLED,
            "initialized": False,
            "message": "RAG engine not loaded",
        }
    return {
        "rag_enabled": RAG_ENABLED,
        **rag_engine.stats,
    }


@app.get("/metrics")
def get_metrics():
    """Returns live monitoring metrics for the chatbot."""
    return {
        **metrics_store,
        "latencies": metrics_store["latencies"][-50:],  # last 50 only
        "uptime_since": metrics_store["start_time"],
    }
