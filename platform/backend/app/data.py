"""Streaming Fakeddit TSV access with official split integrity checks.

No author, subreddit, domain, score, title or label-derived metadata enters model
inputs. Reservoir sampling covers the complete file, rather than its first rows.
Only a bounded sample of text is retained; ID checks use temporary disk SQLite.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from .labels import canonical_task, labels_consistent, parse_label

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "NO_RAW_DATASETS"
SPLITS = ("train", "validation", "test")
SPLIT_ALIASES = {"train": "train", "validate": "validation", "val": "validation",
                 "validation": "validation", "test": "test", "public_test": "test",
                 "test_public": "test"}
SPLIT_BITS = {"train": 1, "validation": 2, "test": 4}
REQUIRED_COLUMNS = {"id", "clean_title", "2_way_label", "3_way_label", "6_way_label"}
MISSING_VALUES = {"", "nan", "none", "null", "[deleted]", "[removed]"}


class DatasetError(ValueError):
    """Dataset schema or split provenance is invalid."""


@dataclass(frozen=True, slots=True)
class Example:
    sample_id: str
    text: str
    label: int
    label2: int
    label3: int
    label6: int
    image_url: str = ""


def canonical_split(split: str) -> str:
    try:
        return SPLIT_ALIASES[split.lower()]
    except KeyError as exc:
        raise DatasetError(f"Unknown split {split!r}; use train, validation or test") from exc


def discover_paths(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, dict[str, Path]]:
    """Accept a parent data root or one official family directory.

    Return canonical families ``all``/``multimodal`` and splits
    ``train``/``validation``/``test``; do not concatenate the families.
    """
    data_root = Path(data_root)
    candidates = {
        "all": [data_root, data_root / "all_samples (also includes non multimodal)",
                data_root / "all_samples"],
        "multimodal": [data_root, data_root / "multimodal_only_samples"],
    }
    filenames = {"train": "train.tsv", "validation": "validate.tsv", "test": "test_public.tsv"}
    found: dict[str, dict[str, Path]] = {}
    for family, directories in candidates.items():
        for directory in directories:
            paths = {split: directory / f"{family}_{name}" for split, name in filenames.items()}
            present = [path.is_file() for path in paths.values()]
            if all(present):
                found[family] = paths
                break
            if any(present):
                missing = [path.name for path in paths.values() if not path.is_file()]
                raise DatasetError(f"Incomplete official {family} splits in {directory}: missing {missing}")
    if not found:
        raise DatasetError(f"No official Fakeddit TSV split files found under {data_root}")
    return found


def iter_rows(path: Path) -> Iterator[dict[str, str]]:
    """Yield UTF-8 TSV records, handling BOMs, quoted tabs and quoted newlines."""
    # A malformed giant field should fail instead of exhausting memory.
    csv.field_size_limit(2_000_000)
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or []))
            raise DatasetError(f"Missing required TSV columns in {path.name}: {missing}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise DatasetError(f"Malformed TSV row ending at line {reader.line_num} in {path.name}")
            yield row


def clean_text(value: str | None) -> str:
    if value is None or value.strip().lower() in MISSING_VALUES:
        return ""
    return " ".join(value.split())


def sample_id(value: str | None) -> str:
    if value is None or value.strip().lower() in MISSING_VALUES:
        return ""
    return value.strip()


def row_to_example(row: dict[str, str], task: str = "binary") -> Example | None:
    """Keep only consistent, explicitly labelled samples with ID and clean_title."""
    task = canonical_task(task)
    sid, text = sample_id(row.get("id")), clean_text(row.get("clean_title"))
    label2 = parse_label(row.get("2_way_label"), 2)
    label3 = parse_label(row.get("3_way_label"), 3)
    label6 = parse_label(row.get("6_way_label"), 6)
    if not sid or not text or not any(character.isalnum() for character in text) or not labels_consistent(label2, label3, label6):
        return None
    labels = {"binary": label2, "three_class": label3, "six_class": label6}
    return Example(sid, text, labels[task], label2, label3, label6,
                   clean_text(row.get("image_url")))


def iter_examples(path: Path, task: str = "binary") -> Iterator[Example]:
    """Stream valid rows from one path; use load_split to sample and guard splits."""
    for row in iter_rows(path):
        example = row_to_example(row, task)
        if example is not None:
            yield example


def cache_directory() -> Path:
    """Temporary indexes live inside the new application, not copied old envs."""
    directory = Path(os.environ.get("FAKEDDIT_CACHE_ROOT", str(Path(__file__).resolve().parents[2] / ".cache")))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def id_digest(sid: str) -> bytes:
    return hashlib.sha256(sid.encode("utf-8")).digest()


def _fingerprint(paths: dict[str, dict[str, Path]]) -> tuple[tuple[str, str, str, int, int], ...]:
    return tuple((family, split, str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
                 for family, split_paths in sorted(paths.items())
                 for split, path in sorted(split_paths.items()))


@lru_cache(maxsize=4)
def _check_split_ids(fingerprint: tuple[tuple[str, str, str, int, int], ...]) -> dict:
    # Hashes rather than raw identifiers are retained in the temporary index.
    with tempfile.TemporaryDirectory(prefix="fakeddit-split-", dir=cache_directory()) as directory:
        with closing(sqlite3.connect(str(Path(directory) / "ids.sqlite"))) as connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA cache_size=-16000")
            connection.execute("CREATE TABLE ids (sid BLOB PRIMARY KEY, mask INTEGER NOT NULL) WITHOUT ROWID")
            counts: dict[str, dict[str, int]] = {}
            for family, split, path, _, _ in fingerprint:
                count = 0
                batch = []
                for row in iter_rows(Path(path)):
                    sid = sample_id(row.get("id"))
                    if not sid:
                        continue
                    count += 1
                    batch.append((id_digest(sid), SPLIT_BITS[split]))
                    if len(batch) == 8192:
                        connection.executemany("INSERT INTO ids VALUES (?,?) ON CONFLICT(sid) "
                                               "DO UPDATE SET mask=mask|excluded.mask", batch)
                        batch.clear()
                connection.executemany("INSERT INTO ids VALUES (?,?) ON CONFLICT(sid) "
                                       "DO UPDATE SET mask=mask|excluded.mask", batch)
                connection.commit()
                counts.setdefault(family, {})[split] = count
            conflicts = connection.execute("SELECT COUNT(*) FROM ids WHERE mask NOT IN (1,2,4)").fetchone()[0]
            if conflicts:
                raise DatasetError(f"Official split ID overlap detected: {conflicts} unique IDs occur "
                                   "in different train/validation/test splits. Training is blocked.")
            return {"cross_split_overlap_ids": 0, "rows_with_id": counts}


def assert_disjoint_splits(data_root: Path = DEFAULT_DATA_ROOT) -> dict:
    """Guard all discovered families together; subset overlap within one split is valid."""
    return _check_split_ids(_fingerprint(discover_paths(data_root)))


def load_split(data_root: Path, split: str, limit: int | None, seed: int = 42,
               task: str = "binary", family: str = "all") -> list[Example]:
    """Deterministically sample unique valid records from a single official split.

    ``limit=None`` intentionally retains all valid text; use a finite limit for
    resource-conscious training. Complete-file scanning is needed for an unbiased
    reservoir and duplicate checks, regardless of limit. Dataset split integrity
    is verified before returning any examples and invalidated on file changes.
    """
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise DatasetError("limit must be a positive integer or None")
    split, task = canonical_split(split), canonical_task(task)
    family = {"all_samples": "all", "multimodal_only_samples": "multimodal"}.get(family, family)
    paths = discover_paths(data_root)
    if family not in paths:
        raise DatasetError(f"Dataset family {family!r} is unavailable")
    assert_disjoint_splits(data_root)
    rng = random.Random(seed)
    reservoir: list[Example] = []
    valid_count = 0
    with tempfile.TemporaryDirectory(prefix="fakeddit-unique-", dir=cache_directory()) as directory:
        with closing(sqlite3.connect(str(Path(directory) / "ids.sqlite"))) as connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA cache_size=-8000")
            connection.execute("CREATE TABLE ids (sid BLOB PRIMARY KEY, label INTEGER NOT NULL) WITHOUT ROWID")
            for row in iter_rows(paths[family][split]):
                example = row_to_example(row, task)
                if example is None:
                    continue
                # The complete label signature also detects contradictory duplicates.
                signature = example.label2 + 2 * example.label3 + 6 * example.label6
                cursor = connection.execute("INSERT OR IGNORE INTO ids VALUES (?,?)",
                                            (id_digest(example.sample_id), signature))
                if cursor.rowcount == 0:
                    old = connection.execute("SELECT label FROM ids WHERE sid=?",
                                             (id_digest(example.sample_id),)).fetchone()[0]
                    if old != signature:
                        raise DatasetError("A duplicated sample ID has contradictory labels; training is blocked")
                    continue
                valid_count += 1
                if limit is None or len(reservoir) < limit:
                    reservoir.append(example)
                else:
                    position = rng.randrange(valid_count)
                    if position < limit:
                        reservoir[position] = example
    if not reservoir:
        raise DatasetError(f"No valid text examples in {family}/{split}")
    return reservoir
