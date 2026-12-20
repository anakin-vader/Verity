"""Opt-in, checkpointed finalization. The existing indexer does not import this.

Production activation requires the separate migration entrypoint and explicit
approval. Each stage and its durable marker commit atomically. No image bytes,
archive or TSV rows are opened by this engine.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time

STAGES = ("normalise_verified", "image_components", "ordinary_guards",
          "input_components", "ready_records", "summary")
STATE_KEY = "finalization_migration"


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


class ActivityConnection:
    """Telemetry proxy; forwards original SQL/iteration order without commits."""
    def __init__(self, db, stage, emit):
        self.db, self.stage, self.emit = db, stage, emit
        self.statement = self.rows = self.vm_callbacks = 0
        self.operation = "starting"
        self.last = time.monotonic()

    def heartbeat(self, force=False):
        current = time.monotonic()
        if force or current - self.last >= 10:
            self.last = current
            self.emit({"status": "indexing", "phase": "finalization", "substage": self.stage,
                       "activity": "uncommitted", "statement_number": self.statement,
                       "operation": self.operation, "rows_observed": self.rows,
                       "sqlite_vm_callbacks": self.vm_callbacks})

    def vm_progress(self):
        self.vm_callbacks += 1
        self.heartbeat()
        return 0

    def execute(self, sql, parameters=()):
        self.statement += 1
        self.operation = " ".join(sql.split())[:200]
        self.heartbeat()
        return ActivityCursor(self.db.execute(sql, parameters), self)

    def executemany(self, sql, parameters):
        self.statement += 1
        self.operation = " ".join(sql.split())[:200]
        self.heartbeat()
        def counted():
            for value in parameters:
                self.rows += 1
                if self.rows % 1024 == 0:
                    self.heartbeat()
                yield value
        return ActivityCursor(self.db.executemany(sql, counted()), self)

    def __getattr__(self, name):
        return getattr(self.db, name)


class ActivityCursor:
    def __init__(self, cursor, owner):
        self.cursor, self.owner = cursor, owner

    def __iter__(self):
        return self

    def __next__(self):
        row = next(self.cursor)
        self.owner.rows += 1
        if self.owner.rows % 1024 == 0:
            self.owner.heartbeat()
        return row

    def fetchmany(self, *args):
        result = self.cursor.fetchmany(*args)
        self.owner.rows += len(result)
        self.owner.heartbeat()
        return result

    def fetchone(self):
        row = self.cursor.fetchone()
        self.owner.rows += int(row is not None)
        self.owner.heartbeat()
        return row

    def fetchall(self):
        result = self.cursor.fetchall()
        self.owner.rows += len(result)
        self.owner.heartbeat()
        return result

    def __getattr__(self, name):
        return getattr(self.cursor, name)


def prerequisites(db, expected_provenance):
    """Require committed source stages and no undecoded mapped inputs."""
    if db.in_transaction:
        raise ValueError("Finalization requires a clean, recovered transaction boundary")
    recorded = db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()
    if not recorded or json.loads(recorded[0]) != expected_provenance:
        raise ValueError("Committed input provenance differs from the migration recipe")
    required = ["inventory_complete"] + ["source_complete:" + key for key in expected_provenance["sources"]]
    for name in required:
        marker = db.execute("SELECT value FROM metadata WHERE key=?", (name,)).fetchone()
        if not marker or json.loads(marker[0]) is not True:
            raise ValueError("Incomplete committed prerequisite: " + name)
    pending = db.execute("SELECT 1 FROM files WHERE status='pending' AND file_id IN "
                         "(SELECT image_file_id FROM input_samples WHERE image_file_id IS NOT NULL) LIMIT 1").fetchone()
    if pending:
        raise ValueError("Mapped official inputs still need image validation")
    if db.execute("SELECT 1 FROM samples WHERE sample_id IS NULL OR sample_id='' OR split NOT IN ('train','validation','test') "
                  "OR typeof(label2)!='integer' OR typeof(label6)!='integer' OR label2 NOT IN (0,1) "
                  "OR label6 NOT BETWEEN 0 AND 5 OR label2!=(label6=0) LIMIT 1").fetchone():
        raise ValueError("Unexpected split or label values in committed samples")
    if db.execute("SELECT 1 FROM input_samples WHERE split NOT IN ('train','validation','test') LIMIT 1").fetchone():
        raise ValueError("Unexpected official input split")
    columns = {row[1]: row for row in db.execute("PRAGMA table_info(samples)")}
    if any(not columns[name][3] for name in ("split", "title_hash", "label2", "label6")):
        raise ValueError("Optimized guards require the original nonnullable schema")


def build_ready_records(db):
    db.execute("DELETE FROM ready_records")
    for split in ("train", "validation", "test"):
        cursor = db.execute("SELECT sample_id FROM samples WHERE split=? AND status='ready' ORDER BY selection_key", (split,))
        slot = 0
        while records := cursor.fetchmany(4096):
            db.executemany("INSERT INTO ready_records VALUES(?,?,?)", [(split, slot+n, row[0]) for n, row in enumerate(records)])
            slot += len(records)
    return {split: db.execute("SELECT COUNT(*) FROM ready_records WHERE split=?", (split,)).fetchone()[0]
            for split in ("train", "validation", "test")}


def basic_summary(db, results):
    return {"counts": {split: dict(db.execute("SELECT status,COUNT(*) FROM samples WHERE split=? GROUP BY status", (split,)))
                       for split in ("train", "validation", "test")},
            "perceptual_guard": results["image_components"], "component_guard": results["input_components"]}


def run_finalization(db, *, expected_provenance, recipe, progress=None, summarize=None, hook=None):
    """Resume only complete atomic stages; never resurrect guarded samples.

    hook(stage,event) is a fault-injection seam for isolated tests. Progress
    activity is observational; only SQLite markers establish committed work.
    """
    from .image_index_support import build_image_components, apply_input_components
    from .image_index_sql import apply_set_based_guards, apply_component_exclusions
    if not isinstance(recipe, str) or not recipe.strip():
        raise ValueError("A nonempty frozen finalization recipe is required")
    prerequisites(db, expected_provenance)
    emit = progress or (lambda event: None)
    invoke = hook or (lambda stage, event: None)
    seal = {"schema_version": 1, "recipe": recipe, "provenance_sha256": canonical_hash(expected_provenance)}
    saved = db.execute("SELECT value FROM metadata WHERE key=?", (STATE_KEY,)).fetchone()
    state = json.loads(saved[0]) if saved else {**seal, "completed_stages": [], "results": {}, "complete": False}
    if not isinstance(state, dict) or any(state.get(key) != value for key, value in seal.items()):
        raise ValueError("Finalization recipe/provenance changed; review required")
    completed = state.get("completed_stages")
    if (not isinstance(completed, list) or any(not isinstance(item, str) for item in completed)
            or not isinstance(state.get("results"), dict)
            or set(state["results"]) != set(completed) or type(state.get("complete")) is not bool):
        raise ValueError("Finalization checkpoint structure is invalid")
    if completed != list(STAGES[:len(completed)]) or len(completed) > len(STAGES):
        raise ValueError("Finalization checkpoint order is invalid")
    summary = db.execute("SELECT value FROM metadata WHERE key='summary'").fetchone()
    if summary:
        if not state.get("complete") or completed != list(STAGES):
            raise ValueError("Existing summary is not a completed matching migration")
        return json.loads(summary[0])
    if state.get("complete"):
        raise ValueError("Completed migration is missing its committed summary")
    if not saved:
        db.execute("INSERT INTO metadata VALUES(?,?)", (STATE_KEY, json.dumps(state)))
        db.commit()
    for stage in STAGES[len(completed):]:
        began = time.monotonic()
        emit({"status": "indexing", "phase": "finalization", "substage": stage,
              "activity": "starting", "completed_stages": list(state["completed_stages"])})
        activity = ActivityConnection(db, stage, emit)
        try:
            db.execute("BEGIN IMMEDIATE")
            db.set_progress_handler(activity.vm_progress, 10000)
            invoke(stage, "before_work")
            if stage == "normalise_verified":
                changed = activity.execute("UPDATE samples SET status='ready' WHERE image_file_id IN "
                                           "(SELECT file_id FROM files WHERE status='verified')").rowcount
                result = {"changed_rows": changed}
            elif stage == "image_components":
                result = build_image_components(activity)
            elif stage == "ordinary_guards":
                result = apply_set_based_guards(activity, progress=lambda event: emit(
                    {"status": "indexing", "phase": "finalization", "substage": stage, "guard": event,
                     "activity": "uncommitted"}))
            elif stage == "input_components":
                replaced = []
                class OriginalGraph:
                    def execute(self, sql, parameters=()):
                        if "SET status='excluded_component_overlap'" in sql:
                            if parameters or replaced:
                                raise ValueError("Original component recipe changed")
                            replaced.append(apply_component_exclusions(activity))
                            return None
                        if "SET status='excluded_duplicate_component'" in sql:
                            if len(replaced) != 1:
                                raise ValueError("Original component guard order changed")
                            return None
                        return activity.execute(sql, parameters)
                    def executemany(self, sql, parameters):
                        return activity.executemany(sql, parameters)
                result = apply_input_components(OriginalGraph())
                if len(replaced) != 1:
                    raise ValueError("Original component guards were not found")
            elif stage == "ready_records":
                result = build_ready_records(activity)
            else:
                result = (summarize or basic_summary)(activity, state["results"])
                activity.execute("INSERT INTO metadata VALUES('summary',?)", (json.dumps(result, allow_nan=False),))
            invoke(stage, "before_commit")
            new_state = {**state, "completed_stages": state["completed_stages"] + [stage],
                         "results": state["results"] | {stage: result}, "complete": stage == "summary"}
            db.execute("UPDATE metadata SET value=? WHERE key=?", (json.dumps(new_state, allow_nan=False), STATE_KEY))
            db.commit()
            state = new_state
            invoke(stage, "after_commit")
            emit({"status": "indexing" if stage != "summary" else "completed", "phase": "finalization",
                  "substage": stage, "activity": "committed", "completed_stages": state["completed_stages"],
                  "elapsed_seconds": time.monotonic() - began})
        except BaseException:
            db.rollback()
            raise
        finally:
            db.set_progress_handler(None, 0)
    return state["results"]["summary"]
