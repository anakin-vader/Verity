"""Public request and prediction contracts, with explicit modality availability."""

from __future__ import annotations

import base64
import binascii
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_TEXT_CHARS = 12_000
MAX_IMAGE_BYTES = 4 * 1024 * 1024


class TextPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(min_length=3, max_length=MAX_TEXT_CHARS)
    model_id: str | None = Field(default=None, min_length=1, max_length=120)

    @field_validator("text")
    @classmethod
    def meaningful_text(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3 or not any(char.isalnum() for char in value):
            raise ValueError("Provide at least three characters containing a letter or number.")
        if "\x00" in value:
            raise ValueError("Text cannot contain null characters.")
        return value


class ImagePredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_base64: str | None = Field(default=None, min_length=1, max_length=5_600_000)
    image_url: str | None = Field(default=None, min_length=1, max_length=2_048)
    model_id: str | None = Field(default=None, min_length=1, max_length=120)

    @field_validator("image_url")
    @classmethod
    def valid_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        parsed = urlsplit(value)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError("Image URL must be an absolute HTTP or HTTPS URL.")
        if parsed.username or parsed.password:
            raise ValueError("Image URL must not contain credentials.")
        return value

    @field_validator("image_base64")
    @classmethod
    def valid_image(cls, value: str | None) -> str | None:
        if value is None:
            return value
        encoded = value
        if value.startswith("data:"):
            prefix, separator, encoded = value.partition(",")
            if not separator or prefix not in {
                "data:image/png;base64",
                "data:image/jpeg;base64",
                "data:image/webp;base64",
            }:
                raise ValueError("Use a base64 PNG, JPEG or WebP image.")
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Image data is not valid base64.") from exc
        if len(decoded) > MAX_IMAGE_BYTES:
            raise ValueError("Image must be 4 MiB or smaller.")
        is_png = decoded.startswith(b"\x89PNG\r\n\x1a\n")
        is_jpeg = decoded.startswith(b"\xff\xd8\xff")
        is_webp = decoded.startswith(b"RIFF") and decoded[8:12] == b"WEBP"
        if not (is_png or is_jpeg or is_webp):
            raise ValueError("Image data must have a PNG, JPEG or WebP signature.")
        return value

    @model_validator(mode="after")
    def one_image_reference(self) -> "ImagePredictionRequest":
        if bool(self.image_base64) == bool(self.image_url):
            raise ValueError("Provide exactly one of image_base64 or image_url.")
        return self


class MultimodalPredictionRequest(ImagePredictionRequest):
    text: str = Field(min_length=3, max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def meaningful_text(cls, value: str) -> str:
        return TextPredictionRequest.meaningful_text(value)


class ClassProbability(BaseModel):
    label: str
    label_id: int
    probability: float = Field(ge=0, le=1)


class InputDiagnostics(BaseModel):
    token_count: int = Field(ge=0)
    unknown_token_ratio: float = Field(ge=0, le=1)
    truncated: bool
    image_width: int | None = Field(default=None, ge=1)
    image_height: int | None = Field(default=None, ge=1)
    image_bytes: int | None = Field(default=None, ge=1)


class TextPredictionResponse(BaseModel):
    model_id: str
    model_name: str
    task: str
    label: str
    label_id: int
    probabilities: list[ClassProbability]
    model_score: float = Field(ge=0, le=1)
    uncertainty: str
    warnings: list[str]
    input: InputDiagnostics
    latency_ms: float = Field(ge=0)
    reliability: "PredictionReliability | None" = None
    modality: str = "text"


class PredictionReliability(BaseModel):
    calibrated: bool
    temperature: float = Field(gt=0)
    status: str
    abstain: bool
    reason: str
    threshold: float | None = Field(default=None, ge=0, le=1)
    validation_evidence: dict | None = None


TextPredictionResponse.model_rebuild()
