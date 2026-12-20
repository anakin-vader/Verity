"""Larger title classifiers; historical Phase 1 constructors remain unchanged."""
from __future__ import annotations
import torch
from torch import nn

def activation(name: str) -> nn.Module:
    if name == "gelu": return nn.GELU()
    if name == "relu": return nn.ReLU()
    if name == "silu": return nn.SiLU()
    raise ValueError(f"Unsupported activation {name}")

class ExpandedMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 2, hidden_dim: int = 256,
                 dropout: float = .3, activation_name: str = "gelu"):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            activation(activation_name), nn.Dropout(dropout), nn.Linear(hidden_dim, 128),
            activation(activation_name), nn.Dropout(dropout), nn.Linear(128, 1 if num_classes == 2 else num_classes))
    def forward(self, features): return self.network(features)

class ExpandedCNN(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 2, embedding_dim: int = 96,
                 channels: int = 96, dropout: float = .4, activation_name: str = "gelu"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embedding_norm = nn.LayerNorm(embedding_dim)
        self.embedding_dropout = nn.Dropout(.1)
        self.convolutions = nn.ModuleList(nn.Conv1d(embedding_dim, channels, k) for k in (2, 3, 4, 5))
        self.activation = activation(activation_name)
        self.classifier = nn.Sequential(nn.LayerNorm(channels * 4 + embedding_dim), nn.Dropout(dropout),
            nn.Linear(channels * 4 + embedding_dim, 192), activation(activation_name), nn.Dropout(dropout),
            nn.Linear(192, 1 if num_classes == 2 else num_classes))
    def forward(self, token_ids):
        mask = (token_ids != 0).unsqueeze(-1)
        embedded = self.embedding_norm(self.embedding(token_ids)) * mask
        mean = embedded.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        values = self.embedding_dropout(embedded).transpose(1, 2)
        valid = mask.transpose(1, 2).float()
        values = nn.functional.pad(values, (0, 4))
        valid = nn.functional.pad(valid, (0, 4))
        pooled = []
        for conv in self.convolutions:
            outputs = self.activation(conv(values))
            windows = nn.functional.max_pool1d(valid, conv.kernel_size[0], stride=1) > 0
            outputs = outputs.masked_fill(~windows, torch.finfo(outputs.dtype).min)
            outputs = outputs.amax(dim=-1)
            # An empty token sequence should produce finite neutral features.
            outputs = torch.where(mask.any(dim=1), outputs, torch.zeros_like(outputs))
            pooled.append(outputs)
        return self.classifier(torch.cat([*pooled, mean], dim=1))

def build_phase2_model(config: dict) -> nn.Module:
    common = {"num_classes": config["num_classes"], "dropout": config.get("dropout", .3),
              "activation_name": config.get("activation", "gelu")}
    if config["architecture"] == "expanded_mlp":
        return ExpandedMLP(config["input_dim"], hidden_dim=config.get("hidden_dim", 256), **common)
    if config["architecture"] == "expanded_cnn":
        return ExpandedCNN(config["vocab_size"], embedding_dim=config.get("embedding_dim", 96),
                           channels=config.get("channels", 96), **common)
    raise ValueError("Unknown Phase 2 architecture")
