"""Expanded text preparation on official Fakeddit splits, with reusable disk caches.

Only clean_title, technical sample IDs and official labels are cached. Held-out
inputs are hashed for exact-text exclusion; held-out targets never govern train
filtering or sampling. The original Phase 1 loaders and artifacts stay untouched.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .data import (DatasetError, Example, assert_disjoint_splits, clean_text,
                   discover_paths, iter_rows, row_to_example)
from .preprocessing import PREPROCESSING_VERSION, normalize_text, tokenize

DEFAULT_AUDIT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "dataset_audit.json"
CACHE_VERSION = "phase2-clean-titles-v1"
SPLITS = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def title_digest(text: str) -> bytes:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).digest()


def _valid_normalized_input(text: str) -> bool:
    return any(any(character.isalnum() for character in token) for token in tokenize(text))


def _verify_sources(data_root: Path) -> tuple[dict, dict, str]:
    if not DEFAULT_AUDIT_PATH.is_file():
        raise DatasetError("A successful dataset_audit.json is required before expanded preparation")
    audit = json.loads(DEFAULT_AUDIT_PATH.read_text(encoding="utf-8"))
    if not audit.get("integrity_passed"):
        raise DatasetError("Dataset audit failed; expanded preparation is blocked")
    paths = discover_paths(data_root)
    if "all" not in paths:
        raise DatasetError("Expanded text preparation requires official all-family files")
    sources = {}
    for family, splits in paths.items():
        for split, path in splits.items():
            name = f"{family}/{split}"
            recorded = audit.get("files", {}).get(name, {})
            before = path.stat()
            actual = sha256_file(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise DatasetError(f"Dataset changed while verifying {name}")
            if actual != recorded.get("sha256") or before.st_size != recorded.get("bytes"):
                raise DatasetError(f"Stale dataset audit for {name}; rerun the read-only audit")
            sources[name] = {"path": str(path.resolve()), "bytes": before.st_size, "sha256": actual}
    assert_disjoint_splits(data_root)
    return paths["all"], sources, sha256_file(DEFAULT_AUDIT_PATH)


def _build_cache(path: Path, paths: dict, sources: dict, audit_sha: str) -> dict:
    exclusions = {split: {"source_rows": 0, "invalid_rows": 0,
                          "normalized_input_without_tokens": 0, "duplicate_id_rows": 0} for split in SPLITS}
    with closing(sqlite3.connect(str(path))) as connection:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA cache_size=-32000")
        connection.execute("CREATE TABLE raw (sample_id TEXT PRIMARY KEY, split TEXT, text TEXT, "
                           "label2 INTEGER, label3 INTEGER, label6 INTEGER, title_hash BLOB) WITHOUT ROWID")
        connection.execute("CREATE TABLE title_groups (split TEXT, title_hash BLOB, signature INTEGER, "
                           "keep_id TEXT, occurrences INTEGER, conflicts INTEGER, "
                           "PRIMARY KEY(split,title_hash)) WITHOUT ROWID")
        connection.execute("CREATE TABLE guards (title_hash BLOB PRIMARY KEY, mask INTEGER) WITHOUT ROWID")
        group_sql = ("INSERT INTO title_groups VALUES (?,?,?,?,1,0) ON CONFLICT(split,title_hash) "
                     "DO UPDATE SET keep_id=MIN(keep_id,excluded.keep_id), occurrences=occurrences+1, "
                     "conflicts=conflicts+(signature!=excluded.signature)")
        guard_sql = ("INSERT INTO guards VALUES (?,?) ON CONFLICT(title_hash) "
                     "DO UPDATE SET mask=mask|excluded.mask")
        for split in SPLITS:
            print(f"Preparing complete official all/{split} into disk cache", flush=True)
            before = paths[split].stat()
            batch_rows, batch_groups, batch_guards = [], [], []
            for row in iter_rows(paths[split]):
                exclusions[split]["source_rows"] += 1
                # This guard uses only held-out inputs, including inputs whose
                # targets are invalid. That must not weaken training exclusion.
                text = clean_text(row.get("clean_title"))
                valid_input = bool(text) and _valid_normalized_input(text)
                digest = title_digest(text) if valid_input else b""
                if split != "train" and valid_input:
                    batch_guards.append((digest, 2 if split == "validation" else 4))
                example = row_to_example(row)
                if example is None:
                    exclusions[split]["invalid_rows"] += 1
                elif not valid_input:
                    exclusions[split]["normalized_input_without_tokens"] += 1
                else:
                    signature = example.label2 + 2 * example.label3 + 6 * example.label6
                    batch_rows.append((example.sample_id, split, example.text,
                                       example.label2, example.label3, example.label6, digest))
                    batch_groups.append((split, digest, signature, example.sample_id))
                if len(batch_rows) + len(batch_guards) >= 8192:
                    connection.executemany("INSERT INTO raw VALUES (?,?,?,?,?,?,?)", batch_rows)
                    connection.executemany(group_sql, batch_groups)
                    connection.executemany(guard_sql, batch_guards)
                    batch_rows.clear()
                    batch_groups.clear()
                    batch_guards.clear()
            connection.executemany("INSERT INTO raw VALUES (?,?,?,?,?,?,?)", batch_rows)
            connection.executemany(group_sql, batch_groups)
            connection.executemany(guard_sql, batch_guards)
            connection.commit()
            after = paths[split].stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise DatasetError(f"Dataset changed during preparation: {split}")
        # Raw IDs must be unique: the independent full-file audit guards this.
        # Do not silently keep an arbitrary contradictory duplicate identifier.
        for split in SPLITS:
            guard_condition = ("COALESCE(g.mask,0)>0" if split == "train" else
                               "(COALESCE(g.mask,0)&4)>0" if split == "validation" else "0")
            rows = connection.execute(
                "SELECT t.occurrences,t.conflicts, " + guard_condition + " FROM title_groups t "
                "LEFT JOIN guards g ON t.title_hash=g.title_hash WHERE t.split=?", (split,))
            heldout_rows = conflicting_rows = conflicting_groups = duplicate_rows = consistent_groups = 0
            for occurrences, conflicts, guarded in rows:
                if guarded:
                    heldout_rows += occurrences
                elif conflicts:
                    conflicting_groups += 1
                    conflicting_rows += occurrences
                else:
                    consistent_groups += 1
                    duplicate_rows += occurrences - 1
            exclusions[split] |= {
                "heldout_title_rows": heldout_rows,
                "conflicting_title_groups": conflicting_groups,
                "conflicting_title_rows": conflicting_rows,
                "duplicate_title_rows": duplicate_rows,
                "retained_unique_titles": consistent_groups,
            }
        connection.execute("CREATE TABLE samples (sample_id TEXT PRIMARY KEY, split TEXT, text TEXT, "
                           "label2 INTEGER, label3 INTEGER, label6 INTEGER, title_hash BLOB) WITHOUT ROWID")
        connection.execute(
            "INSERT INTO samples SELECT r.* FROM raw r JOIN title_groups t "
            "ON r.split=t.split AND r.title_hash=t.title_hash AND r.sample_id=t.keep_id "
            "LEFT JOIN guards g ON r.title_hash=g.title_hash WHERE t.conflicts=0 AND "
            "(r.split='test' OR (r.split='validation' AND (COALESCE(g.mask,0)&4)=0) OR "
            "(r.split='train' AND COALESCE(g.mask,0)=0))")
        connection.execute("CREATE UNIQUE INDEX unique_split_titles ON samples(split,title_hash)")
        connection.execute("CREATE INDEX samples_split_ids ON samples(split,sample_id)")
        clean_counts = {split: connection.execute("SELECT COUNT(*) FROM samples WHERE split=?", (split,)).fetchone()[0]
                        for split in SPLITS}
        metadata = {"cache_version": CACHE_VERSION, "preprocessing_version": PREPROCESSING_VERSION,
                    "dataset_audit_sha256": audit_sha, "sources": sources,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "full_clean_counts": clean_counts, "exclusions": exclusions}
        connection.execute("CREATE TABLE metadata (json TEXT NOT NULL)")
        connection.execute("INSERT INTO metadata VALUES (?)", (json.dumps(metadata),))
        connection.execute("DROP TABLE raw")
        connection.execute("DROP TABLE title_groups")
        connection.execute("DROP TABLE guards")
        connection.commit()
        connection.execute("VACUUM")
    return metadata


def _sample(connection: sqlite3.Connection, split: str, limit: int | None, seed: int) -> list[Example]:
    rng = random.Random(seed)
    result = []
    for count, (sid, text, label2, label3, label6) in enumerate(connection.execute(
            "SELECT sample_id,text,label2,label3,label6 FROM samples WHERE split=? ORDER BY sample_id", (split,)), 1):
        example = Example(sid, text, label2, label2, label3, label6)
        if limit is None or len(result) < limit:
            result.append(example)
        else:
            position = rng.randrange(count)
            if position < limit:
                result[position] = example
    return result


def example_id_digest(examples: list[Example]) -> str:
    return hashlib.sha256("\n".join(sorted(row.sample_id for row in examples)).encode("utf-8")).hexdigest()


def _class_counts(examples: list[Example]) -> dict:
    return {name: {str(label): counts.get(label, 0) for label in range(classes)}
            for name, classes, counts in (
                ("binary", 2, Counter(row.label2 for row in examples)),
                ("three_class", 3, Counter(row.label3 for row in examples)),
                ("six_class", 6, Counter(row.label6 for row in examples)))}


def prepare_splits(data_root: Path, cache_root: Path, train_limit: int | None = 300000,
                   validation_limit: int | None = 30000, test_limit: int | None = 20000,
                   seed: int = 42) -> tuple[list[Example], list[Example], list[Example], dict]:
    """Verify immutable sources, clean entire official splits, then sample uniformly.

    Cache construction is independent of limits and seed. All title checks happen
    before bounded reservoir sampling. ``None`` uses every retained official row.
    A cached rebuild never uses author/subreddit/score/domain metadata or images.
    """
    limits = {"train": train_limit, "validation": validation_limit, "test": test_limit}
    if any(limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0)
           for limit in limits.values()):
        raise DatasetError("Split limits must be positive integers or None")
    paths, sources, audit_sha = _verify_sources(Path(data_root))
    cache_root = Path(cache_root).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps({"sources": sources, "audit_sha": audit_sha,
                                    "version": CACHE_VERSION, "preprocessing": PREPROCESSING_VERSION},
                                   sort_keys=True).encode("utf-8")).hexdigest()[:20]
    cache_path = cache_root / f"{CACHE_VERSION}-{key}.sqlite"
    cache_reused = cache_path.is_file()
    if not cache_reused:
        # Directory and database are wholly owned by this preparation operation.
        # Close the SQLite handle before TemporaryDirectory removes it on Windows.
        with tempfile.TemporaryDirectory(prefix="phase2-build-", dir=cache_root) as temporary:
            temporary_path = Path(temporary) / "clean.sqlite"
            try:
                _build_cache(temporary_path, paths, sources, audit_sha)
            except sqlite3.IntegrityError as exc:
                raise DatasetError("Duplicate official sample IDs detected during expanded preparation") from exc
            temporary_path.replace(cache_path)
    with closing(sqlite3.connect(str(cache_path))) as connection:
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise DatasetError("Prepared cache is damaged; choose a fresh cache directory")
        metadata = json.loads(connection.execute("SELECT json FROM metadata").fetchone()[0])
        if metadata.get("sources") != sources or metadata.get("dataset_audit_sha256") != audit_sha:
            raise DatasetError("Prepared cache provenance mismatch")
        samples = {split: _sample(connection, split, limits[split], seed + offset)
                   for offset, split in enumerate(SPLITS)}
    if any(not rows for rows in samples.values()):
        raise DatasetError("Cleaning left an empty official split; expanded training is blocked")
    scope = {"schema_version": 2, "family": "all", "seed": seed,
             "official_splits_preserved": True, "cache_path": str(cache_path), "cache_reused": cache_reused,
             "cache_version": CACHE_VERSION, "dataset_audit_sha256": audit_sha, "sources": sources,
             "preprocessing_version": PREPROCESSING_VERSION, "full_clean_counts": metadata["full_clean_counts"],
             "exclusions": metadata["exclusions"], "requested_limits": limits,
             "train_samples": len(samples["train"]), "validation_samples": len(samples["validation"]),
             "test_samples": len(samples["test"]),
             "class_counts": {split: _class_counts(rows) for split, rows in samples.items()},
             "split_id_sha256": {split: example_id_digest(rows) for split, rows in samples.items()},
             "split_title_sha256": {split: hashlib.sha256(b"".join(sorted(title_digest(row.text) for row in rows))).hexdigest()
                                    for split, rows in samples.items()},
             "subset_sampling": "Seeded reservoir over every clean unique title in the official split; filtering precedes sampling",
             "duplicate_policy": "Exclude every contradictory label2/3/6 title group; keep minimum sample ID for consistent duplicates",
             "test_scope": "Cleaned official public-test rows or a bounded subset; not an unchanged full-benchmark score",
             "heldout_guard": "Full validation/public-test normalized inputs only; no held-out targets used for training exclusions",
             "exclusion_count_priority": "Mutually exclusive row exclusions: invalid input, held-out title, contradictory label group, consistent duplicate title",
             "text_feature_column": "clean_title",
             "cached_fields": ["sample_id", "split", "text", "label2", "label3", "label6", "title_hash"]}
    return samples["train"], samples["validation"], samples["test"], scope


def partition_validation(examples: list[Example], seed: int = 42, tuning_fraction: float = .5,
                         calibration_fraction: float = .25) -> dict[str, list[Example]]:
    """Separate tuning, calibration and evaluation with deterministic ID hashes.

    These remain subdivisions of official validation. Public test is independent
    and untouched. Hash partitioning does not inspect targets or dataset ordering.
    """
    if not (0 < tuning_fraction < 1 and 0 < calibration_fraction < 1 and
            tuning_fraction + calibration_fraction < 1):
        raise DatasetError("Validation fractions must be positive and sum to less than one")
    ids, titles = set(), set()
    result = {"tuning": [], "calibration": [], "evaluation": []}
    for example in examples:
        digest = title_digest(example.text)
        if example.sample_id in ids or digest in titles:
            raise DatasetError("Validation partition requires unique IDs and normalized titles")
        ids.add(example.sample_id)
        titles.add(digest)
        hashed = hashlib.sha256(f"{seed}\0{example.sample_id}".encode("utf-8")).digest()
        position = int.from_bytes(hashed[:8], "big") / 2**64
        name = ("tuning" if position < tuning_fraction else "calibration"
                if position < tuning_fraction + calibration_fraction else "evaluation")
        result[name].append(example)
    return result
