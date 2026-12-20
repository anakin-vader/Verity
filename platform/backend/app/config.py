"""Configuration for the new platform; the historical application is untouched."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PLATFORM_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    artifact_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("VERITY_ARTIFACT_DIR", str(PLATFORM_ROOT / "artifacts"))
        ).expanduser().resolve()
    )
    dataset_root: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FAKEDDIT_DATA_ROOT", str(PLATFORM_ROOT / "artifacts" / "NO_RAW_DATASETS"))
        ).expanduser().resolve()
    )
    frontend_dir: Path = field(default_factory=lambda: PLATFORM_ROOT / "frontend" / "dist")
    max_request_bytes: int = 6 * 1024 * 1024
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.environ.get(
                "VERITY_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        )
    )
