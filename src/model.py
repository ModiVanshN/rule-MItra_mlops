"""
Rule-Mitra Neural Network Model
Simple feedforward classifier for intent detection.
"""

import torch
import torch.nn as nn


class ChatbotModel(nn.Module):
    """
    3-layer feedforward neural network for intent classification.
    Input:  Bag-of-Words vector (size = vocab_size)
    Output: Logits for each intent tag
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super(ChatbotModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
