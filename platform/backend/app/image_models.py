"""Small, from-scratch image and paired text-image classifiers; no downloads."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from .phase2_models import build_phase2_model, activation


class ImageEncoder(nn.Module):
    def __init__(self, features: int = 96, activation_name: str = "relu"):
        super().__init__()
        layers = []
        incoming = 3
        for channels in (16, 32, 64):
            layers.extend([
                nn.Conv2d(incoming, channels, 3, padding=1),
                nn.GroupNorm(4, channels), activation(activation_name), nn.MaxPool2d(2),
            ])
            incoming = channels
        self.network = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Linear(64, features), activation(activation_name))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class CompactImageCNN(nn.Module):
    def __init__(self, num_classes: int = 2, dropout: float = .3, activation_name: str = "relu"):
        super().__init__()
        self.encoder = ImageEncoder(activation_name=activation_name)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(96, 1 if num_classes == 2 else num_classes))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(images))


class TextImageFusion(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 2, dropout: float = .3, activation_name: str = "relu"):
        super().__init__()
        self.image_encoder = ImageEncoder(activation_name=activation_name)
        self.embedding = nn.Embedding(vocab_size, 48, padding_idx=0)
        self.text_convolution = nn.Conv1d(48, 64, 3)
        self.text_activation = activation(activation_name)
        self.classifier = nn.Sequential(nn.Linear(160, 96), activation(activation_name), nn.Dropout(dropout),
                                        nn.Linear(96, 1 if num_classes == 2 else num_classes))

    def forward(self, images: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = F.pad(self.embedding(token_ids).transpose(1, 2), (0, 2))
        mask = F.pad((token_ids != 0).float().unsqueeze(1), (0, 2))
        valid = F.max_pool1d(mask, 3, stride=1) > 0
        convolved = self.text_activation(self.text_convolution(embedded))
        pooled = convolved.masked_fill(~valid, torch.finfo(convolved.dtype).min).amax(-1)
        # Defensive empty-text behavior; normal paired records require meaningful text.
        pooled = torch.where(valid.any(-1), pooled, torch.zeros_like(pooled))
        return self.classifier(torch.cat([self.image_encoder(images), pooled], dim=1))


class ResNetImageEncoder(nn.Module):
    """Random-initialized ResNet18; constructing this never downloads weights."""
    features = 512

    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        self.network = resnet18(weights=None)
        self.network.fc = nn.Identity()

    def forward(self, images):
        return self.network(images)


class ImageClassifier(nn.Module):
    def __init__(self, backbone: str, num_classes: int, dropout: float):
        super().__init__()
        self.encoder = make_image_encoder(backbone)
        features = 96 if backbone == "compact_cnn" else 512
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 1 if num_classes == 2 else num_classes))

    def forward(self, images):
        return self.classifier(self.encoder(images))


def make_image_encoder(backbone: str, activation_name: str = "relu"):
    if backbone == "compact_cnn":
        return ImageEncoder(activation_name=activation_name)
    if backbone == "resnet18":
        return ResNetImageEncoder()
    raise ValueError("Unsupported image backbone")


class WarmStartFusion(nn.Module):
    """Uses a trainable Phase 2A CNN feature encoder and an image encoder.

    Their weights are copied by the trainer. All constructor arguments and
    encoder weights live in the resulting bundle; inference needs no originals.
    """
    def __init__(self, config: dict):
        super().__init__()
        from .phase2_models import activation
        text_config = config["text_encoder_config"]
        if text_config.get("architecture") != "expanded_cnn":
            raise ValueError("Warm-start fusion requires the compatible expanded CNN text encoder")
        self.image_encoder = make_image_encoder(config["image_backbone"], config.get("image_encoder_config", {}).get("activation", "relu"))
        self.text_encoder = build_phase2_model(text_config)
        text_features = text_config.get("channels", 96) * 4 + text_config.get("embedding_dim", 96)
        # Replacing only the classifier exposes the same pooled features without
        # copying or changing the existing Phase 2A model implementation.
        self.text_encoder.classifier = nn.Identity()
        image_features = 96 if config["image_backbone"] == "compact_cnn" else 512
        self.classifier = nn.Sequential(nn.LayerNorm(text_features + image_features),
            nn.Linear(text_features + image_features, 192), activation(config.get("activation", "gelu")),
            nn.Dropout(config.get("dropout", .3)), nn.Linear(192, 1 if config["num_classes"] == 2 else 6))
        self.encoders_frozen = bool(config.get("freeze_encoders", False))
        if self.encoders_frozen:
            for encoder in (self.image_encoder, self.text_encoder):
                encoder.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.encoders_frozen:
            self.image_encoder.eval()
            self.text_encoder.eval()
        return self

    def encode(self, images, token_ids):
        return torch.cat((self.image_encoder(images), self.text_encoder(token_ids)), dim=1)

    def forward(self, images, token_ids):
        return self.classifier(self.encode(images, token_ids))


def build_image_model(config: dict) -> nn.Module:
    classes = config["num_classes"]
    if classes not in (2, 6):
        raise ValueError("Image models support the verified binary or six-class taxonomy.")
    if config["modality"] == "image":
        if config.get("image_backbone", "compact_cnn") != "compact_cnn":
            return ImageClassifier(config["image_backbone"], classes, config.get("dropout", .3))
        return CompactImageCNN(classes, config.get("dropout", .3), config.get("activation", "relu"))
    if config["modality"] == "multimodal":
        if config.get("text_encoder") == "expanded_cnn":
            return WarmStartFusion(config)
        return TextImageFusion(config["vocab_size"], classes, config.get("dropout", .3), config.get("activation", "relu"))
    raise ValueError("modality must be image or multimodal")
