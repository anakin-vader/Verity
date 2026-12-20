"""Read-only checks for a stopped/recovered migration copy; no live DB access."""
from __future__ import annotations

import hashlib
import json
import uuid


def preserved_fingerprint(db):
    """Stream immutable input/signature fields; excludes finalization outputs."""
    queries = {
        "files": "SELECT file_id,relative_path,stem,bytes,mtime_ns,status,sha256,width,height,rgb_sha256,dhash,dhash_useful FROM files ORDER BY file_id",
        "samples": "SELECT sample_id,split,clean_title,title_hash,linked_id,label2,label6,image_file_id,selection_key FROM samples ORDER BY sample_id",
        "input_samples": "SELECT sample_id,split,title_hash,linked_id,image_file_id FROM input_samples ORDER BY sample_id",
        "input_titles": "SELECT split,title_hash FROM input_titles ORDER BY split,title_hash",
    }
    result = {}
    for name, sql in queries.items():
        digest, count = hashlib.sha256(), 0
        for row in db.execute(sql):
            digest.update(json.dumps(tuple(row), separators=(",", ":"), ensure_ascii=True).encode() + b"\n")
            count += 1
        result[name] = {"rows": count, "sha256": digest.hexdigest()}
    return result


def validate_committed_inputs(db):
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite integrity_check failed; finalization is blocked")
    conditions = [
        ("SELECT 1 FROM files WHERE status NOT IN ('pending','verified','corrupt') LIMIT 1", "Unexpected image validation status"),
        ("SELECT 1 FROM samples WHERE sample_id IS NULL OR sample_id='' OR split NOT IN ('train','validation','test') "
         "OR typeof(label2)!='integer' OR typeof(label6)!='integer' OR label2 NOT IN (0,1) "
         "OR label6 NOT BETWEEN 0 AND 5 OR label2!=(label6=0) LIMIT 1", "Invalid official split/label semantics"),
        ("SELECT 1 FROM files WHERE bytes=0 AND status!='corrupt' LIMIT 1", "Empty images were not rejected"),
        ("SELECT 1 FROM files WHERE status='verified' AND (typeof(bytes)!='integer' OR typeof(mtime_ns)!='integer' "
         "OR bytes<=0 OR mtime_ns<0 OR typeof(sha256)!='text' OR length(sha256)!=64 "
         "OR sha256 GLOB '*[^0-9a-f]*' OR typeof(rgb_sha256)!='text' OR length(rgb_sha256)!=64 "
         "OR rgb_sha256 GLOB '*[^0-9a-f]*' OR typeof(dhash)!='text' OR length(dhash)!=16 OR dhash GLOB '*[^0-9a-f]*' "
         "OR typeof(width)!='integer' OR typeof(height)!='integer' OR width<=0 OR height<=0 OR width*height>32000000 "
         "OR typeof(dhash_useful)!='integer' OR dhash_useful NOT IN (0,1)) LIMIT 1",
         "Verified image signatures/dimensions are incomplete or invalid"),
        ("SELECT 1 FROM samples s LEFT JOIN input_samples i USING(sample_id) WHERE i.sample_id IS NULL "
         "OR i.split!=s.split OR i.title_hash!=s.title_hash OR i.linked_id!=s.linked_id "
         "OR i.image_file_id IS NOT s.image_file_id LIMIT 1", "Sample/input mapping differs"),
        ("SELECT 1 FROM input_samples i LEFT JOIN files f ON f.file_id=i.image_file_id "
         "WHERE i.image_file_id IS NOT NULL AND f.file_id IS NULL LIMIT 1", "Dangling input image mapping"),
        ("SELECT 1 FROM input_samples WHERE split NOT IN ('train','validation','test') LIMIT 1", "Noncanonical input split"),
    ]
    for sql, reason in conditions:
        if db.execute(sql).fetchone():
            raise ValueError(reason)
    return {"integrity_check": "ok", "label_semantics_verified": True,
            "empty_images": db.execute("SELECT COUNT(*) FROM files WHERE bytes=0").fetchone()[0],
            "file_status_counts": dict(db.execute("SELECT status,COUNT(*) FROM files GROUP BY status"))}


def validate_finalized_outputs(db):
    """Set-based invariant checks; test targets never choose eligibility."""
    checks = [
        ("SELECT 1 FROM samples s JOIN input_samples i USING(sample_id) WHERE s.component_id IS NOT i.component_id LIMIT 1",
         "Sample/input component assignment differs"),
        ("SELECT 1 FROM samples s LEFT JOIN files f ON f.file_id=s.image_file_id WHERE s.status='ready' "
         "AND (f.status IS NULL OR f.status!='verified' OR s.component_id IS NULL) LIMIT 1", "Ineligible ready sample"),
        ("SELECT 1 FROM samples s LEFT JOIN ready_records r USING(sample_id) WHERE s.status='ready' "
         "AND (r.sample_id IS NULL OR r.split!=s.split) LIMIT 1", "Ready records are incomplete"),
        ("SELECT 1 FROM ready_records r LEFT JOIN samples s USING(sample_id) WHERE s.sample_id IS NULL "
         "OR s.status!='ready' OR r.split!=s.split LIMIT 1", "Ready records include excluded samples"),
        ("SELECT 1 FROM ready_records GROUP BY split HAVING MIN(slot)!=0 OR MAX(slot)!=COUNT(*)-1 LIMIT 1", "Ready slots are not contiguous"),
        ("SELECT 1 FROM samples WHERE status='ready' GROUP BY split,title_hash HAVING COUNT(*)>1 LIMIT 1", "Same-split duplicate title survived"),
        ("SELECT 1 FROM samples s JOIN files f ON f.file_id=s.image_file_id WHERE s.status='ready' "
         "AND f.sha256 IS NOT NULL GROUP BY s.split,f.sha256 HAVING COUNT(*)>1 LIMIT 1", "Same-split duplicate bytes survived"),
        ("SELECT 1 FROM samples WHERE status='ready' AND component_id IS NOT NULL GROUP BY component_id HAVING COUNT(*)>1 LIMIT 1", "Duplicate/leaking ready component survived"),
    ]
    for sql, reason in checks:
        if db.execute(sql).fetchone():
            raise ValueError(reason)
    tag = "validation_priority_" + uuid.uuid4().hex
    db.execute("SAVEPOINT finalized_output_validation")
    try:
        db.execute(f"CREATE TEMP TABLE {tag}(component_id INTEGER PRIMARY KEY,priority INTEGER NOT NULL)")
        db.execute(f"INSERT INTO {tag} SELECT component_id,MAX(CASE split WHEN 'test' THEN 2 WHEN 'validation' THEN 1 ELSE 0 END) "
                   "FROM input_samples WHERE component_id IS NOT NULL GROUP BY component_id")
        if db.execute(f"SELECT 1 FROM samples s JOIN {tag} p ON p.component_id=s.component_id WHERE s.status='ready' "
                      "AND p.priority>CASE s.split WHEN 'train' THEN 0 WHEN 'validation' THEN 1 ELSE 2 END LIMIT 1").fetchone():
            raise ValueError("Held-out input component leakage survived")
    finally:
        db.execute(f"DROP TABLE IF EXISTS temp.{tag}")
        db.execute("RELEASE SAVEPOINT finalized_output_validation")
    # Match exactly the original deterministic selection-key ordering.
    for split in ("train", "validation", "test"):
        left = db.execute("SELECT sample_id FROM samples WHERE split=? AND status='ready' ORDER BY selection_key", (split,))
        right = db.execute("SELECT sample_id FROM ready_records WHERE split=? ORDER BY slot", (split,))
        sentinel = object()
        while True:
            a, b = next(left, sentinel), next(right, sentinel)
            if a is sentinel and b is sentinel:
                break
            if a is sentinel or b is sentinel or tuple(a) != tuple(b):
                raise ValueError("Ready record ordering differs from original selection policy")
    return {"completed_output_invariants_verified": True,
            "ready_counts": {split: db.execute("SELECT COUNT(*) FROM ready_records WHERE split=?", (split,)).fetchone()[0]
                             for split in ("train", "validation", "test")}}
