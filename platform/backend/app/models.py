"""PyTorch models return logits; losses handle numerically stable activations."""
from __future__ import annotations

import torch
from torch import nn


class TextMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 2, hidden_dim: int = 128, dropout: float = 0.35):
        super().__init__()
        outputs = 1 if num_classes == 2 else num_classes
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, outputs),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 2, embedding_dim: int = 48,
                 channels: int = 48, dropout: float = 0.35):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(embedding_dim, channels, k) for k in (3, 4, 5))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels * 3, 64),
                                        nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(64, 1 if num_classes == 2 else num_classes))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(token_ids).transpose(1, 2)
        # Entirely padded windows cannot contribute learned bias to max pooling.
        mask = (token_ids != 0).float().unsqueeze(1)
        # Include the same end-of-title windows for every padded sequence length.
        embeddings = torch.nn.functional.pad(embeddings, (0, 4))
        mask = torch.nn.functional.pad(mask, (0, 4))
        pooled = []
        for convolution in self.convolutions:
            values = torch.relu(convolution(embeddings))
            valid = torch.nn.functional.max_pool1d(mask, convolution.kernel_size[0], stride=1) > 0
            values = values.masked_fill(~valid, torch.finfo(values.dtype).min)
            pooled.append(values.amax(dim=-1))
        return self.classifier(torch.cat(pooled, dim=1))


def build_model(config: dict) -> nn.Module:
    architecture = config["architecture"]
    if architecture in {"expanded_mlp", "expanded_cnn"}:
        from .phase2_models import build_phase2_model
        return build_phase2_model(config)
    if architecture == "mlp":
        return TextMLP(config["input_dim"], config["num_classes"], config.get("hidden_dim", 128), config.get("dropout", .35))
    if architecture == "cnn":
        return TextCNN(config["vocab_size"], config["num_classes"], config.get("embedding_dim", 48),
                       config.get("channels", 48), config.get("dropout", .35))
    raise ValueError(f"Unknown architecture: {architecture}")
