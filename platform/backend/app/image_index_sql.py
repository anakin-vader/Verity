"""Opt-in production SQL derived from the parity-tested isolated prototype.
Existing workers never import this module.
"""
import hashlib
import re
import time
import uuid
from tools.guard_optimization import original_statements, SOURCE

def apply_set_based_guards(db, progress=None):
    """Materialize indexed keys/keepers at each stage; do not commit the caller.

    All-status conflict and held-out image groups are kept. Keeper snapshots
    are rebuilt from CURRENT ready rows, after preceding exclusions, so exact
    status/ID selection matches the mutable original statements. Test labels
    never determine another split's eligibility. SQL NULL SHA values do not
    match; NULL sample IDs retain SQLite comparison semantics.
    """
    tag = 'guard_opt_' + uuid.uuid4().hex
    titles, media, splits, conflicts, keepers = [tag + '_' + key for key in ('titles', 'media', 'splits', 'conflicts', 'keepers')]
    created = []
    statistics = []
    media_ready = False

    def table(name, ddl):
        db.execute(f'CREATE TEMP TABLE {name} ({ddl})')
        created.append(name)

    def images():
        nonlocal media_ready
        if media_ready:
            return
        table(media, 'sample_rowid INTEGER PRIMARY KEY,sample_id TEXT,split TEXT NOT NULL,sha256 TEXT NOT NULL,label2 INTEGER NOT NULL,label6 INTEGER NOT NULL')
        db.execute(f'INSERT INTO {media} SELECT s.rowid,s.sample_id,s.split,f.sha256,s.label2,s.label6 FROM samples s JOIN files f ON f.file_id=s.image_file_id WHERE f.sha256 IS NOT NULL')
        db.execute(f'CREATE INDEX {media}_key ON {media}(split,sha256,sample_id)')
        table(splits, 'split TEXT NOT NULL,sha256 TEXT NOT NULL,PRIMARY KEY(split,sha256)')
        db.execute(f'INSERT INTO {splits} SELECT split,sha256 FROM {media} GROUP BY split,sha256')
        media_ready = True
    try:
        for number, (original_sql, parameters) in enumerate(original_statements()):
            stage = re.search("SET status='([^']+)'", original_sql).group(1)
            started = time.perf_counter()
            if progress:
                progress({'stage': stage, 'position': number, 'status': 'started'})
            sql, bindings = (original_sql, parameters)
            if stage == 'excluded_duplicate_title':
                table(titles, 'split TEXT NOT NULL,title_hash TEXT NOT NULL,keeper TEXT,PRIMARY KEY(split,title_hash)')
                db.execute(f"INSERT INTO {titles} SELECT split,title_hash,MIN(sample_id) FROM samples WHERE status='ready' GROUP BY split,title_hash")
                sql = f"UPDATE samples AS a SET status='excluded_duplicate_title' WHERE status='ready' AND EXISTS (SELECT 1 FROM {titles} k WHERE k.split=a.split AND k.title_hash=a.title_hash AND k.keeper<a.sample_id)"
            elif stage == 'excluded_image_overlap':
                images()
                earlier, *later = parameters
                marks = ','.join(('?' for _ in later))
                sql = f"UPDATE samples SET status='excluded_image_overlap' WHERE split=? AND status='ready' AND rowid IN (SELECT m.sample_rowid FROM {media} m WHERE m.split=? AND EXISTS (SELECT 1 FROM {splits} h WHERE h.split IN ({marks}) AND h.sha256=m.sha256))"
                bindings = (earlier, earlier, *later)
            elif stage == 'excluded_conflicting_image':
                images()
                table(conflicts, 'split TEXT NOT NULL,sha256 TEXT NOT NULL,PRIMARY KEY(split,sha256)')
                db.execute(f"INSERT INTO {conflicts} SELECT split,sha256 FROM {media} WHERE split!='test' GROUP BY split,sha256 HAVING MIN(label2)!=MAX(label2) OR MIN(label6)!=MAX(label6)")
                sql = f"UPDATE samples SET status='excluded_conflicting_image' WHERE split!='test' AND status='ready' AND rowid IN (SELECT m.sample_rowid FROM {media} m JOIN {conflicts} c ON c.split=m.split AND c.sha256=m.sha256)"
            elif stage == 'excluded_duplicate_image':
                images()
                table(keepers, 'split TEXT NOT NULL,sha256 TEXT NOT NULL,keeper TEXT,PRIMARY KEY(split,sha256)')
                db.execute(f"INSERT INTO {keepers} SELECT m.split,m.sha256,MIN(m.sample_id) FROM {media} m JOIN samples s ON s.rowid=m.sample_rowid WHERE s.status='ready' GROUP BY m.split,m.sha256")
                sql = f"UPDATE samples SET status='excluded_duplicate_image' WHERE status='ready' AND rowid IN (SELECT m.sample_rowid FROM {media} m JOIN {keepers} k ON k.split=m.split AND k.sha256=m.sha256 WHERE k.keeper<m.sample_id)"
            changed = db.execute(sql, bindings).rowcount
            result = {'stage': stage, 'position': number, 'status': 'completed', 'changed_rows': changed, 'elapsed_seconds': time.perf_counter() - started}
            statistics.append(result)
            if progress:
                progress(result)
        return {'recipe': 'isolated-set-based-guards-v1', 'stages': statistics, 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    finally:
        for name in reversed(created):
            db.execute(f'DROP TABLE IF EXISTS temp.{name}')

def apply_component_exclusions(db):
    """Replace broad per-row component split scans with input-only priorities.

    Graph/component IDs must already have been populated by the unchanged
    graph builder. NULL components never match. The original selective
    same-split duplicate-component statement remains unchanged.
    """
    name = 'guard_opt_component_priority_' + uuid.uuid4().hex
    db.execute(f'CREATE TEMP TABLE {name}(component_id INTEGER PRIMARY KEY,priority INTEGER NOT NULL)')
    try:
        db.execute(f"INSERT INTO {name} SELECT component_id,MAX(CASE split WHEN 'train' THEN 0 WHEN 'validation' THEN 1 WHEN 'test' THEN 2 ELSE -1 END) FROM input_samples WHERE component_id IS NOT NULL GROUP BY component_id")
        overlap = db.execute(f"UPDATE samples AS a SET status='excluded_component_overlap' WHERE status='ready' AND EXISTS (SELECT 1 FROM {name} p WHERE p.component_id=a.component_id AND p.priority> CASE a.split WHEN 'train' THEN 0 WHEN 'validation' THEN 1 ELSE 2 END)").rowcount
        duplicate = db.execute("UPDATE samples AS a SET status='excluded_duplicate_component' WHERE status='ready' AND EXISTS (SELECT 1 FROM samples b WHERE b.status='ready' AND b.split=a.split AND b.component_id=a.component_id AND b.sample_id<a.sample_id)").rowcount
        return {'overlap_changed_rows': overlap, 'duplicate_changed_rows': duplicate}
    finally:
        db.execute(f'DROP TABLE IF EXISTS temp.{name}')
