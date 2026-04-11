"""
Prediction / Inference for Rule-Mitra Chatbot
Loads trained PyTorch model and returns intent-based responses.
"""

import random
import torch
import torch.nn.functional as F

from src.model import ChatbotModel
from src.data_pipeline import tokenize, bag_of_words, stem

# Confidence threshold - below this we return "unknown" response
CONFIDENCE_THRESHOLD = 0.60


def load_model(model_path: str = "data/rule_mitra_model.pth"):
    """Load trained model and metadata."""
    data = torch.load(model_path, weights_only=False)
    model = ChatbotModel(
        data["input_size"],
        data["hidden_size"],
        data["output_size"],
    )
    model.load_state_dict(data["model_state"])
    model.eval()
    return model, data["vocab"], data["tags"]


def predict(
    sentence: str,
    model: ChatbotModel,
    vocab: list,
    tags: list,
    intents: dict,
) -> dict:
    """
    Run inference on a user sentence.
    Returns dict with: response, tag, confidence
    """
    tokens = tokenize(sentence)
    bow = bag_of_words(tokens, vocab)
    bow_tensor = torch.tensor(bow, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        output = model(bow_tensor)
        probs = F.softmax(output, dim=1)
        confidence, predicted_idx = torch.max(probs, dim=1)

    confidence = confidence.item()
    tag = tags[predicted_idx.item()]

    if confidence < CONFIDENCE_THRESHOLD:
        tag = "unknown"

    # Find matching response
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            response = random.choice(intent["responses"])
            break
    else:
        response = "I'm not sure about that. Please try rephrasing."

    return {
        "response": response,
        "tag": tag,
        "confidence": round(confidence, 4),
    }
