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
