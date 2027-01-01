# Rule-Mitra Chatbot — MLOps Project
> Gujarat Government Policy Chatbot with full MLOps pipeline

Built for GTU Semester 8 Major Project | Vishwakarma Government Engineering College

---

## Project Stack
| Layer | Tool |
|---|---|
| NLP | NLTK (tokenize, stem, BoW) |
| Model | PyTorch (FeedForward NN) |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| API | FastAPI |
| Containerization | Docker + Docker Compose |
| CI/CD | GitHub Actions |

---

## Project Structure
```
rule-mitra/
├── data/
│   ├── intents.json          # Gujarat govt policy intents (raw data)
│   ├── processed_data.pkl    # Output of data pipeline
│   └── rule_mitra_model.pth  # Trained PyTorch model
├── src/
│   ├── data_pipeline.py      # Tokenize + BoW vectorize
│   ├── model.py              # PyTorch NN architecture
│   ├── train.py              # Training + MLflow tracking
│   └── predict.py            # Inference logic
├── api/
│   └── main.py               # FastAPI app
├── tests/
│   └── test_pipeline.py      # pytest unit tests
├── .github/workflows/
│   └── ci_cd.yml             # GitHub Actions CI/CD
├── dvc.yaml                  # DVC pipeline
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quick Start (Local)

### 1. Clone and install
```bash
git clone https://github.com/YOUR_USERNAME/rule-mitra.git
cd rule-mitra
pip install -r requirements.txt
```

### 2. Run data pipeline
```bash
python -m src.data_pipeline
# Output: data/processed_data.pkl
```

### 3. Train model
```bash
python -m src.train
# Output: data/rule_mitra_model.pth
# MLflow tracking: http://localhost:5000
```

### 4. View MLflow experiments
```bash
mlflow ui
# Open: http://localhost:5000
```

### 5. Start FastAPI server
```bash
uvicorn api.main:app --reload
# Open: http://localhost:8000/docs
```

### 6. Test the chatbot
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Tell me about Namo Lakshmi Yojana"}'
```

---

## DVC Pipeline (Data Versioning)
```bash
dvc init
dvc repro          # Run full pipeline
dvc dag            # View pipeline DAG
```

---

## Docker
```bash
# Build and run everything
docker-compose up --build

# API: http://localhost:8000
# MLflow UI: http://localhost:5000
```

---

## Run Tests
```bash
pytest tests/ -v
```

### RAG persistence regression tests

Run the FAISS persistence tests without downloading a transformer model or using an LLM API:

```bash
pip install numpy faiss-cpu python-dotenv langchain-text-splitters
python -m unittest discover -s tests -p 'test_vector_store.py' -v
```

The vector store rejects missing, malformed, empty or structurally inconsistent persisted indexes and clears in-memory state after a failed load. The RAG engine can then rebuild the index from local documents. This validates the number and shape of metadata records, not whether equally sized files came from the same generation; use only trusted persisted files.


---

## Offline intent evaluation

Measure performance using held-out predictions without importing PyTorch, NLTK, MLflow or other ML dependencies. Provide UTF-8 JSON Lines containing `expected`, `predicted` and `confidence` (a finite number between 0 and 1). For threshold comparisons, provide the **raw top-predicted intent before abstention**, rather than the already-filtered response returned by the inference API.

Example synthetic records in `predictions.jsonl`:

```jsonl
{"expected":"greeting","predicted":"greeting","confidence":0.95}
{"expected":"goodbye","predicted":"greeting","confidence":0.42}
{"expected":"unknown","predicted":"greeting","confidence":0.20}
```

```bash
python -m src.evaluate_predictions predictions.jsonl --threshold 0.60
python -m src.evaluate_predictions predictions.jsonl --threshold 0.75 --output report.json
python -m unittest discover -s tests -p 'test_evaluate_predictions.py' -v
```

The report contains overall accuracy, macro F1, per-intent precision/recall/F1/support, a confusion matrix (rows are expected labels, columns are predictions), coverage and accuracy among non-abstained predictions. If nothing is accepted, accepted accuracy is `null`. Predictions with confidence strictly below the threshold are classified as `unknown`; coverage is the fraction whose resulting label is not `unknown`.

Use a held-out dataset for meaningful evaluation. The sample above illustrates the input format, not actual chatbot performance. This tool evaluates predictions only; it does not train a model or generate predictions.

---

## CI/CD (GitHub Actions)
Push to `main` triggers:
1. Lint (flake8) + Test (pytest)
2. Retrain model automatically
3. Build Docker image
4. Push to Docker Hub
5. Deploy to server

**Setup Secrets in GitHub:**
- `DOCKER_USERNAME` / `DOCKER_PASSWORD`
- `DEPLOY_HOST` / `DEPLOY_USER` / `DEPLOY_KEY`

---

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| POST | `/chat` | Send message, get response |
| GET | `/health` | Health check |
| GET | `/metrics` | Live monitoring stats |
| GET | `/docs` | Interactive Swagger UI |

---

## MLOps Concepts Covered
- **Data Pipeline**: NLTK preprocessing with DVC versioning
- **Experiment Tracking**: MLflow logs params, metrics, model artifacts
- **Model Versioning**: MLflow model registry + DVC data versioning
- **Model Serving**: FastAPI REST API with structured JSON logging
- **Monitoring**: Request logging, confidence tracking, latency metrics
- **CI/CD**: GitHub Actions auto-retrain → Docker build → Deploy
- **Containerization**: Docker + Docker Compose for reproducible deployment
