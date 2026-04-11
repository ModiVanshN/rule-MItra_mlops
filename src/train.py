"""
Training Script for Rule-Mitra Chatbot
- Loads preprocessed data from data pipeline
- Trains PyTorch model
- Tracks everything with MLflow (params, metrics, model artifact)
- Saves model for serving

DVC stage: dvc run -n train python src/train.py
"""

import os
import pickle
import json

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import mlflow
import mlflow.pytorch

from src.model import ChatbotModel
from src.data_pipeline import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------- Hyperparameters ----------
HYPERPARAMS = {
    "hidden_size": 64,
    "batch_size": 8,
    "learning_rate": 0.001,
    "num_epochs": 80,
    "processed_data_path": "data/processed_data.pkl",
    "model_output_path": "data/rule_mitra_model.pth",
}


def train():
    # 1. Ensure data is processed
    if not os.path.exists(HYPERPARAMS["processed_data_path"]):
        logger.info("No processed data found. Running data pipeline first...")
        run_pipeline()

    # 2. Load processed data
    with open(HYPERPARAMS["processed_data_path"], "rb") as f:
        data = pickle.load(f)

    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.long)
    vocab = data["vocab"]
    tags = data["tags"]

    input_size = len(vocab)
    output_size = len(tags)
    logger.info(f"Input size: {input_size}, Output size: {output_size}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 3. DataLoader
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(
        dataset,
        batch_size=HYPERPARAMS["batch_size"],
        shuffle=True,
    )

    # 4. Model, optimizer, loss
    model = ChatbotModel(input_size, HYPERPARAMS["hidden_size"], output_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=HYPERPARAMS["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    # 5. MLflow run
    mlflow.set_experiment("rule-mitra-chatbot")

    with mlflow.start_run(run_name="training-run"):

        # Log hyperparameters
        mlflow.log_params({
            "hidden_size": HYPERPARAMS["hidden_size"],
            "batch_size": HYPERPARAMS["batch_size"],
            "learning_rate": HYPERPARAMS["learning_rate"],
            "num_epochs": HYPERPARAMS["num_epochs"],
            "vocab_size": input_size,
            "num_tags": output_size,
        })

        logger.info("Starting training...")
        model.train()
        best_loss = float("inf")

        for epoch in range(HYPERPARAMS["num_epochs"]):
            total_loss = 0.0
            correct = 0
            total = 0

            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == y_batch).sum().item()
                total += y_batch.size(0)

            avg_loss = total_loss / len(loader)
            accuracy = correct / total * 100

            # Log every 10 epochs
            if (epoch + 1) % 10 == 0:
                mlflow.log_metrics(
                    {"loss": avg_loss, "accuracy": accuracy},
                    step=epoch + 1,
                )
                logger.info(
                    f"Epoch [{epoch+1}/{HYPERPARAMS['num_epochs']}] "
                    f"Loss: {avg_loss:.4f} | Accuracy: {accuracy:.1f}%"
                )

            if avg_loss < best_loss:
                best_loss = avg_loss

        # 6. Save model checkpoint
        model.to('cpu')  # move to CPU before saving state dict for portability
        model_data = {
            "model_state": model.state_dict(),
            "input_size": input_size,
            "hidden_size": HYPERPARAMS["hidden_size"],
            "output_size": output_size,
            "vocab": vocab,
            "tags": tags,
        }
        os.makedirs("data", exist_ok=True)
        torch.save(model_data, HYPERPARAMS["model_output_path"])
        logger.info(f"Model saved to {HYPERPARAMS['model_output_path']}")

        # 7. Log final metrics to MLflow
        # Note: mlflow.log_artifact() is skipped — Airflow container (uid 50000) lacks write
        # permission to the MLflow server's artifact store. Model is saved to data/ volume.
        mlflow.log_metrics({"best_loss": best_loss, "final_accuracy": accuracy})

        run_id = mlflow.active_run().info.run_id
        logger.info(f"MLflow Run ID: {run_id}")
        logger.info(f"Training complete! Final accuracy: {accuracy:.1f}%")

        return run_id, accuracy


if __name__ == "__main__":
    run_id, accuracy = train()
    print(f"\n=== Training Complete ===")
    print(f"  MLflow Run ID : {run_id}")
    print(f"  Final Accuracy: {accuracy:.1f}%")
    print(f"  Model saved   : data/rule_mitra_model.pth")
    print(f"\nView MLflow UI: mlflow ui  (then open http://localhost:5000)")
