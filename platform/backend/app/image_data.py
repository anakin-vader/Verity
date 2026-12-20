"""Extracted-file indexing and streaming paired data with official split guards.

Archives, HTTP image references and historical models are never opened here.
Only unique local filenames whose stems exactly match official multimodal IDs
can become training inputs. All index/artifact writes are new application data.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import warnings
from concurrent.futures import ThreadPoolExecutor
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import DatasetError, assert_disjoint_splits, canonical_split, discover_paths, iter_rows, row_to_example
from .labels import canonical_task
from .preprocessing import Vocabulary, normalize_text
from .image_index_support import image_signatures, build_image_components, apply_input_components


INDEX_VERSION = "fakeddit-extracted-images-v2"
IMAGE_PREPROCESSING_VERSION = "rgb-resize-minus-one-to-one-v1"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_IMAGE_PIXELS = 32_000_000
MAX_IMAGE_BYTES = 64 * 1024 * 1024


def pillow_modules():
    try:
        from PIL import Image, ImageEnhance, ImageOps
    except ImportError as exc:
        raise DatasetError("Pillow is required. Use the documented isolated image/GPU environment.") from exc
    return Image, ImageEnhance, ImageOps


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rgb_image(path: Path):
    Image, _, ImageOps = pillow_modules()
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds the 64 MiB decoding bound.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path,formats=["JPEG","PNG","WEBP","BMP"]) as source:
                if source.format not in {"JPEG","PNG","WEBP","BMP"}:
                    raise ValueError("Unsupported image decoder format; no external decoder is invoked.")
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds the 32 megapixel decoding bound.")
                source.verify()
            with Image.open(path,formats=["JPEG","PNG","WEBP","BMP"]) as source:
                if source.format not in {"JPEG","PNG","WEBP","BMP"}:
                    raise ValueError("Unsupported image decoder format.")
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("The image could not be decoded safely.") from exc
    return image


def image_tensor(path: Path, size: int = 128, *, augment: bool = False, seed: int = 42) -> torch.Tensor:
    if not 32 <= size <= 512:
        raise ValueError("image_size must be between 32 and 512.")
    Image, ImageEnhance, ImageOps = pillow_modules()
    image = read_rgb_image(path)
    if augment:
        rng = random.Random(seed)
        # Preserve document structure; no flips that would reverse written text.
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(.9, 1.1))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(.9, 1.1))
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=(127, 127, 127))
    array = np.asarray(image, dtype=np.float32).copy() / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _readonly(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{quote(path.resolve().as_posix(), safe='/:')}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _schema(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=NORMAL;
        PRAGMA cache_size=-16000;
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE files (
            file_id INTEGER PRIMARY KEY, relative_path TEXT UNIQUE NOT NULL, stem TEXT NOT NULL,
            bytes INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            sha256 TEXT, width INTEGER, height INTEGER, rgb_sha256 TEXT, dhash TEXT,
            dhash_useful INTEGER, component_id INTEGER
        );
        CREATE INDEX files_by_stem ON files(stem);
        CREATE INDEX files_by_sha ON files(sha256);
        CREATE TABLE samples (
            sample_id TEXT PRIMARY KEY, split TEXT NOT NULL, clean_title TEXT NOT NULL,
            title_hash TEXT NOT NULL, linked_id TEXT NOT NULL, label2 INTEGER NOT NULL,
            label6 INTEGER NOT NULL, image_file_id INTEGER, status TEXT NOT NULL,
            selection_key TEXT NOT NULL, component_id INTEGER
        );
        CREATE INDEX samples_by_title ON samples(title_hash,split);
        CREATE INDEX samples_by_link ON samples(linked_id,split);
        CREATE INDEX samples_by_file ON samples(image_file_id,split);
        CREATE INDEX samples_by_selection ON samples(split,status,selection_key);
        CREATE INDEX samples_by_component ON samples(component_id,split,status,sample_id);
        CREATE TABLE input_samples (sample_id TEXT PRIMARY KEY,split TEXT NOT NULL,title_hash TEXT NOT NULL,
            linked_id TEXT NOT NULL,image_file_id INTEGER,component_id INTEGER) WITHOUT ROWID;
        CREATE INDEX input_by_component ON input_samples(component_id,split);
        CREATE TABLE perceptual_bands (file_id INTEGER,band INTEGER,value INTEGER,PRIMARY KEY(file_id,band)) WITHOUT ROWID;
        CREATE INDEX perceptual_lookup ON perceptual_bands(band,value,file_id);
        CREATE TABLE input_titles (split TEXT NOT NULL, title_hash TEXT NOT NULL,
                                   PRIMARY KEY(split,title_hash)) WITHOUT ROWID;
        CREATE TABLE ready_records (
            split TEXT NOT NULL, slot INTEGER NOT NULL, sample_id TEXT NOT NULL UNIQUE,
            PRIMARY KEY(split,slot)
        ) WITHOUT ROWID;
    """)


def _apply_guards(connection: sqlite3.Connection) -> None:
    # Held-out *inputs* determine overlap exclusions; held-out labels never choose training rows.
    for earlier, later in (("train", ("validation", "test")), ("validation", ("test",))):
        marks = ",".join("?" for _ in later)
        connection.execute(
            f"UPDATE samples AS a SET status='excluded_title_overlap' WHERE split=? AND "
            f"EXISTS(SELECT 1 FROM input_titles b WHERE b.split IN ({marks}) AND b.title_hash=a.title_hash)",
            (earlier, *later),
        )
        # Direct parent-child/sibling Reddit submissions are not independent samples.
        connection.execute(
            f"UPDATE samples AS a SET status='excluded_link_overlap' WHERE split=? AND "
            f"((a.linked_id!='' AND a.linked_id IN (SELECT sample_id FROM samples WHERE split IN ({marks}))) "
            f"OR (a.linked_id!='' AND a.linked_id IN (SELECT linked_id FROM samples WHERE split IN ({marks}) AND linked_id!='')) "
            f"OR a.sample_id IN (SELECT linked_id FROM samples WHERE split IN ({marks}) AND linked_id!=''))",
            (earlier, *later, *later, *later),
        )
    # Contradictory groups are removed completely within each split. Do not choose their first label.
    connection.execute("""
        UPDATE samples SET status='excluded_conflicting_title' WHERE split!='test' AND status='ready' AND (split,title_hash) IN
        (SELECT split,title_hash FROM samples GROUP BY split,title_hash
         HAVING MIN(label2)!=MAX(label2) OR MIN(label6)!=MAX(label6))
    """)
    connection.execute("""
        UPDATE samples AS a SET status='excluded_duplicate_title'
        WHERE status='ready' AND EXISTS (SELECT 1 FROM samples b WHERE b.status='ready'
        AND b.split=a.split AND b.title_hash=a.title_hash AND b.sample_id<a.sample_id)
    """)
    for earlier, later in (("train", ("validation", "test")), ("validation", ("test",))):
        marks = ",".join("?" for _ in later)
        connection.execute(
            f"UPDATE samples AS a SET status='excluded_image_overlap' WHERE split=? AND status='ready' "
            f"AND EXISTS(SELECT 1 FROM samples b JOIN files fb ON fb.file_id=b.image_file_id "
            f"JOIN files fa ON fa.file_id=a.image_file_id WHERE b.split IN ({marks}) "
            "AND fa.sha256 IS NOT NULL AND fa.sha256=fb.sha256)", (earlier, *later),
        )
    connection.execute("""
        UPDATE samples AS a SET status='excluded_conflicting_image' WHERE split!='test' AND status='ready'
        AND EXISTS (SELECT 1 FROM samples b JOIN files fb ON fb.file_id=b.image_file_id
         JOIN files fa ON fa.file_id=a.image_file_id WHERE b.split=a.split
         AND fa.sha256 IS NOT NULL AND fa.sha256=fb.sha256
         AND (a.label2!=b.label2 OR a.label6!=b.label6))
    """)
    # Files with different names but identical bytes also need same-split deduplication.
    connection.execute("""
        UPDATE samples AS a SET status='excluded_duplicate_image'
        WHERE status='ready' AND EXISTS (SELECT 1 FROM samples b
        JOIN files fb ON fb.file_id=b.image_file_id JOIN files fa ON fa.file_id=a.image_file_id
        WHERE b.status='ready' AND b.split=a.split AND b.sample_id<a.sample_id
        AND fa.sha256 IS NOT NULL AND fa.sha256=fb.sha256)
    """)


def _image_coverage_summary(connection: sqlite3.Connection) -> dict:
    """Report asset/mapping health independently of eligibility exclusions.

    Filtering can overwrite a sample's original missing/ambiguous/corrupt
    status. Reconstruct its mapping from immutable file metadata, without
    reading targets or classifying unexamined files as valid images.
    """
    file_counts = dict(connection.execute("SELECT status,COUNT(*) FROM files GROUP BY status"))
    file_bytes = dict(connection.execute("SELECT status,COALESCE(SUM(bytes),0) FROM files GROUP BY status"))
    known_empty = connection.execute("SELECT COUNT(*) FROM files WHERE bytes=0").fetchone()[0]
    duplicate_stems, ambiguous_files = connection.execute(
        "SELECT COUNT(*),COALESCE(SUM(n),0) FROM "
        "(SELECT COUNT(*) AS n FROM files GROUP BY stem HAVING COUNT(*)>1)"
    ).fetchone()
    mapping_counts = {split: {} for split in ("train", "validation", "test")}
    for split, status, count in connection.execute("""
        SELECT split,mapping_status,COUNT(*) FROM (
            SELECT s.sample_id,s.split,
                CASE WHEN COUNT(f.file_id)=0 THEN 'missing'
                     WHEN COUNT(f.file_id)>1 THEN 'ambiguous'
                     WHEN MAX(f.status)='verified' THEN 'mapped_valid'
                     WHEN MAX(f.status)='corrupt' THEN 'mapped_corrupt'
                     ELSE 'mapped_not_decoded' END AS mapping_status
            FROM samples s LEFT JOIN files f ON f.stem=s.sample_id
            GROUP BY s.sample_id,s.split
        ) GROUP BY split,mapping_status
    """):
        mapping_counts[split][status] = count
    decoded = file_counts.get("verified", 0) + file_counts.get("corrupt", 0) - known_empty
    return {
        "mapping_counts": mapping_counts,
        "mapping_count_scope": "Unique valid-labelled multimodal records before leakage/duplicate eligibility exclusions; official families are not combined observations",
        "image_inventory": {
            "total_image_files": sum(file_counts.values()),
            "total_image_bytes": sum(file_bytes.values()),
            "decoded_image_files": decoded,
            "valid_decoded_image_files": file_counts.get("verified", 0),
            "corrupt_decoded_image_files": file_counts.get("corrupt", 0) - known_empty,
            "known_empty_image_files": known_empty,
            "invalid_image_files": file_counts.get("corrupt", 0),
            "not_decoded_image_files": file_counts.get("pending", 0) + known_empty,
            "all_inventory_images_decoded": decoded == sum(file_counts.values()),
            "all_inventory_images_validated": file_counts.get("pending", 0) == 0,
            "decode_scope": "Unique image mappings referenced by official input records; zero-byte assets are rejected without decoding; nonempty unmapped and ambiguous assets are not decoded and their validity is unknown",
            "duplicate_filename_stems": duplicate_stems,
            "files_with_duplicate_filename_stems": ambiguous_files,
            "supported_filename_extensions": sorted(IMAGE_EXTENSIONS),
            "other_extensions": "Excluded from this image inventory; consult the completed extraction report for all archive members",
        },
    }


def build_image_index(data_root: Path, image_root: Path, output_db: Path, *, seed: int = 42,
                      synthetic: bool = False, resume: bool = False, workers: int = 4,
                      extraction_receipts: Path | None = None, progress_path: Path | None = None,
                      stop_after_files: int | None = None) -> dict:
    """Build/resume a new index; existing sources and image files remain read-only."""
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four bounded decoding workers")
    original_image_root=Path(image_root)
    if original_image_root.is_symlink() or (hasattr(original_image_root,"is_junction") and original_image_root.is_junction()):
        raise DatasetError("The extracted image root must not be a symlink or junction.")
    image_root, output_db = Path(image_root).resolve(), Path(os.path.abspath(output_db)).resolve()
    if not image_root.is_dir():
        raise DatasetError("image_root must be an already extracted image directory; archives are unsupported.")
    if output_db.exists() and not resume:
        raise FileExistsError("Refusing to overwrite an existing image index; explicitly resume or choose a new path.")
    if output_db.is_relative_to(image_root):
        raise DatasetError("Keep the writable index outside the read-only extracted image directory.")
    if output_db.is_relative_to(Path(data_root).resolve()):
        raise DatasetError("Keep the writable index outside the read-only external TSV directories.")
    if progress_path:
        from tools.archive_stream import distinct_paths
        progress_resolved=progress_path.resolve()
        if progress_resolved.is_relative_to(image_root) or progress_resolved.is_relative_to(Path(data_root).resolve()):
            raise DatasetError("Progress outputs must stay outside read-only image/TSV directories.")
        distinct_paths({"index":output_db,"progress":progress_path,"extraction_receipts":extraction_receipts,
                        "progress_temporary":progress_path.with_name(progress_path.name+'.pending')})
    pillow_modules()
    discovered = discover_paths(Path(data_root))
    if "multimodal" not in discovered:
        raise DatasetError("All three official multimodal TSV splits are required.")
    assert_disjoint_splits(Path(data_root))
    sources = {f"{family}/{split}":file_sha256(path)
               for family,paths in discovered.items() for split,path in paths.items()}
    if not synthetic:
        from .phase2_data import DEFAULT_AUDIT_PATH
        audit=json.loads(DEFAULT_AUDIT_PATH.read_text(encoding="utf-8"))
        if not audit.get("integrity_passed") or any(audit["files"].get(key,{}).get("sha256")!=value for key,value in sources.items()):
            raise DatasetError("Official TSV audit is missing/stale; indexing is blocked.")
    receipt_connection = None
    receipt_root = None
    receipt_provenance = None
    if extraction_receipts:
        receipt_connection = _readonly(Path(extraction_receipts))
        completed = receipt_connection.execute("SELECT value FROM metadata WHERE key='completed'").fetchone()
        ownership = receipt_connection.execute("SELECT value FROM metadata WHERE key='ownership'").fetchone()
        if not completed or not json.loads(completed[0]).get("completed") or not ownership:
            receipt_connection.close()
            raise DatasetError("Extraction must be completely verified before indexing.")
        receipt_root = Path(json.loads(ownership[0])["destination"]).resolve()
        if not image_root.is_relative_to(receipt_root):
            receipt_connection.close()
            raise DatasetError("Extraction receipt belongs to another image root.")
        receipt_provenance = {"path":str(Path(extraction_receipts).resolve()),
                              "sha256":file_sha256(Path(extraction_receipts)),
                              "archive_sha256":json.loads(completed[0])["archive_sha256"]}
    provenance={"index_version":INDEX_VERSION,"image_root":str(image_root),"data_root":str(Path(data_root).resolve()),
                "seed":seed,"synthetic":synthetic,"sources":sources,"extraction_receipt":receipt_provenance}
    output_db.parent.mkdir(parents=True, exist_ok=True)
    skipped = Counter()
    started = time.monotonic()
    last_progress = 0.
    def progress(db, phase, force=False):
        nonlocal last_progress
        now=time.monotonic()
        if not force and now-last_progress<15:
            return
        last_progress=now
        value={"status":"indexing","phase":phase,"index":str(output_db),"workers":workers,
               "elapsed_seconds":now-started,"files":dict(db.execute("SELECT status,COUNT(*) FROM files GROUP BY status"))}
        if progress_path:
            from tools.check_image_archive import write_json
            write_json(progress_path,value)
        print(json.dumps(value),flush=True)
    def unsafe(path):
        return path.is_symlink() or (hasattr(path,"is_junction") and path.is_junction())
    try:
        with closing(sqlite3.connect(output_db)) as connection:
            # SQLite spills large sort/group operations into this owned index
            # directory, never beside the external sources or in system temp.
            temporary_root=str(output_db.parent).replace("'","''")
            connection.execute(f"PRAGMA temp_store_directory='{temporary_root}'")
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone():
                _schema(connection)
                connection.execute("INSERT INTO metadata VALUES('provenance',?)",(json.dumps(provenance),))
                connection.commit()
            else:
                recorded=connection.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()
                if not resume or not recorded or json.loads(recorded[0])!=provenance:
                    raise DatasetError("Index resume provenance does not match immutable inputs.")
                summary=connection.execute("SELECT value FROM metadata WHERE key='summary'").fetchone()
                if summary:
                    return json.loads(summary[0])
            saved_skipped=connection.execute("SELECT value FROM metadata WHERE key='skipped'").fetchone()
            if saved_skipped:
                skipped=Counter(json.loads(saved_skipped[0]))
            def done(stage):
                return connection.execute("SELECT 1 FROM metadata WHERE key=?",(stage,)).fetchone() is not None
            def complete(stage):
                connection.execute("INSERT OR REPLACE INTO metadata VALUES(?,?)",(stage,"true"))
                connection.commit()
            if not done("inventory_complete"):
                batch=[]
                for directory, subdirectories, filenames in os.walk(image_root, followlinks=False):
                    subdirectories[:] = sorted(name for name in subdirectories if not unsafe(Path(directory)/name))
                    for name in sorted(filenames):
                        path=Path(directory)/name
                        if path.suffix.lower() not in IMAGE_EXTENSIONS or unsafe(path) or not path.resolve().is_relative_to(image_root):
                            continue
                        try:
                            stat=path.stat()
                            relative=path.relative_to(image_root).as_posix()
                            old=connection.execute("SELECT bytes,mtime_ns FROM files WHERE relative_path=?",(relative,)).fetchone()
                            if old and old!=(stat.st_size,stat.st_mtime_ns):
                                raise DatasetError("Extracted file changed during inventory resume.")
                            if not old:
                                batch.append((relative,path.stem,stat.st_size,stat.st_mtime_ns))
                        except OSError:
                            skipped["unreadable_file_metadata"]+=1
                        if len(batch)>=4096:
                            connection.executemany("INSERT INTO files(relative_path,stem,bytes,mtime_ns) VALUES(?,?,?,?)",batch)
                            connection.commit()
                            batch.clear()
                        progress(connection,"inventory")
                connection.executemany("INSERT INTO files(relative_path,stem,bytes,mtime_ns) VALUES(?,?,?,?)",batch)
                complete("inventory_complete")
            # Empty archive members are known invalid regardless of TSV
            # mapping. Preserve their files/receipts, but never decode/train
            # them or describe them as merely unexamined assets.
            connection.execute("UPDATE files SET status='corrupt' WHERE bytes=0 AND status='pending'")
            connection.commit()
            receipt_inventory=None
            if receipt_connection:
                prefix=image_root.relative_to(receipt_root).as_posix()
                prefix="" if prefix=="." else prefix+"/"
                expected_count=expected_bytes=0
                for relative,size in receipt_connection.execute("SELECT relative_path,bytes FROM files"):
                    if relative.startswith(prefix) and Path(relative).suffix.lower() in IMAGE_EXTENSIONS:
                        expected_count+=1
                        expected_bytes+=size
                actual_count,actual_bytes=connection.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM files").fetchone()
                if (actual_count,actual_bytes)!=(expected_count,expected_bytes):
                    raise DatasetError("Extracted image inventory count/bytes differ from completed extraction receipts.")
                receipt_inventory={"image_files":actual_count,"image_bytes":actual_bytes,"matched_completed_receipts":True}
            # Each source-file stage is committed atomically. Interrupted TSV
            # parsing rolls back that stage instead of double-counting rows.
            for family,paths in discovered.items():
                for split,path in paths.items():
                    stage=f"source_complete:{family}/{split}"
                    if done(stage):
                        continue
                    for row in iter_rows(path):
                        title=normalize_text(row.get("clean_title",""))
                        title_hash=hashlib.sha256(title.encode()).hexdigest() if title else ""
                        if title_hash:
                            connection.execute("INSERT OR IGNORE INTO input_titles VALUES(?,?)",(split,title_hash))
                        sid=(row.get("id") or "").strip()
                        linked=(row.get("linked_submission_id") or "").strip().removeprefix("t3_")
                        if linked.lower() in {"none","nan","null"}:
                            linked=""
                        matches=connection.execute("SELECT file_id FROM files WHERE stem=? LIMIT 2",(sid,)).fetchall() if sid else []
                        image_id=matches[0][0] if len(matches)==1 else None
                        if sid:
                            old=connection.execute("SELECT split,title_hash,linked_id,image_file_id FROM input_samples WHERE sample_id=?",(sid,)).fetchone()
                            inputs=(split,title_hash,linked,image_id)
                            if old and old!=inputs:
                                raise DatasetError("Conflicting duplicate input sample ID; indexing is blocked.")
                            connection.execute("INSERT OR IGNORE INTO input_samples VALUES(?,?,?,?,?,NULL)",(sid,*inputs))
                        if family!="multimodal":
                            continue
                        example=row_to_example(row)
                        if example is None:
                            skipped[f"{split}_invalid_record"]+=1
                            continue
                        old=connection.execute("SELECT split,clean_title,label2,label6 FROM samples WHERE sample_id=?",(example.sample_id,)).fetchone()
                        if old:
                            if old!=(split,example.text,example.label2,example.label6):
                                raise DatasetError("Conflicting duplicate sample ID; image indexing is blocked.")
                            skipped[f"{split}_duplicate_id"]+=1
                            continue
                        status="ready" if len(matches)==1 else "ambiguous" if matches else "missing"
                        connection.execute("INSERT INTO samples(sample_id,split,clean_title,title_hash,linked_id,label2,label6,image_file_id,status,selection_key) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (example.sample_id,split,example.text,title_hash,linked,example.label2,example.label6,image_id,status,
                             hashlib.sha256(f"{seed}:{example.sample_id}".encode()).hexdigest()))
                    connection.execute("INSERT OR REPLACE INTO metadata VALUES('skipped',?)",(json.dumps(dict(skipped)),))
                    complete(stage)
                    progress(connection,"tsv_inputs",True)
            saved_skipped=connection.execute("SELECT value FROM metadata WHERE key='skipped'").fetchone()
            skipped=Counter(json.loads(saved_skipped[0])) if saved_skipped else skipped
            connection.execute("UPDATE samples SET status='corrupt' WHERE image_file_id IN (SELECT file_id FROM files WHERE status='corrupt')")
            connection.commit()
            def decode(record):
                fid,relative,expected_bytes,expected_mtime,source_sha=record
                path=image_root/relative
                try:
                    if unsafe(path) or not path.resolve().is_relative_to(image_root):
                        raise ValueError("Unsafe local image path")
                    image=read_rgb_image(path)
                    try:
                        rgb,dhash,useful=image_signatures(image)
                        width,height=image.size
                    finally:
                        image.close()
                    digest=source_sha or file_sha256(path)
                    stat=path.stat()
                    if (stat.st_size,stat.st_mtime_ns)!=(expected_bytes,expected_mtime):
                        raise ValueError("Image changed during indexing")
                    return ("verified",digest,width,height,rgb,dhash,int(useful),fid)
                except (OSError,ValueError,Warning):
                    return ("corrupt",None,None,None,None,None,None,fid)
            decoded_this_run=hash_reused=0
            cursor=connection.execute("SELECT file_id,relative_path,bytes,mtime_ns FROM files WHERE status='pending' AND file_id IN "
                                      "(SELECT image_file_id FROM input_samples WHERE image_file_id IS NOT NULL) ORDER BY file_id")
            with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="fakeddit-decode") as pool:
                while records:=cursor.fetchmany(min(128,max(1,stop_after_files-decoded_this_run)) if stop_after_files else 128):
                    jobs=[]
                    for fid,relative,size,mtime in records:
                        source_sha=None
                        if receipt_connection:
                            receipt_path=(image_root/relative).relative_to(receipt_root).as_posix()
                            receipt=receipt_connection.execute("SELECT bytes,mtime_ns,sha256 FROM files WHERE relative_path=?",(receipt_path,)).fetchone()
                            if receipt and (receipt[0],receipt[1])==(size,mtime):
                                source_sha=receipt[2]
                                hash_reused+=1
                        jobs.append((fid,relative,size,mtime,source_sha))
                    results=list(pool.map(decode,jobs))
                    connection.executemany("UPDATE files SET status=?,sha256=?,width=?,height=?,rgb_sha256=?,dhash=?,dhash_useful=? WHERE file_id=?",results)
                    corrupt_ids=[result[-1] for result in results if result[0]=='corrupt']
                    if corrupt_ids:
                        # Use the existing image-file lookup index for this
                        # bounded batch, rather than rescanning hundreds of
                        # thousands of file statuses after every 128 decodes.
                        marks=','.join('?' for _ in corrupt_ids)
                        connection.execute(f"UPDATE samples SET status='corrupt' WHERE image_file_id IN ({marks})",corrupt_ids)
                    connection.commit()
                    decoded_this_run+=len(results)
                    progress(connection,"decode_hash")
                    if stop_after_files and decoded_this_run>=stop_after_files:
                        return {"completed":False,"status":"checkpointed","decoded_this_run":decoded_this_run,"index":str(output_db)}
            connection.execute("UPDATE samples SET status='ready' WHERE image_file_id IN (SELECT file_id FROM files WHERE status='verified')")
            progress(connection,"image_components",True)
            image_components=build_image_components(connection)
            _apply_guards(connection)
            component_guard=apply_input_components(connection)
            connection.execute("DELETE FROM ready_records")
            for split in ("train","validation","test"):
                cursor=connection.execute("SELECT sample_id FROM samples WHERE split=? AND status='ready' ORDER BY selection_key",(split,))
                slot=0
                while records:=cursor.fetchmany(4096):
                    connection.executemany("INSERT INTO ready_records VALUES(?,?,?)",[(split,slot+n,row[0]) for n,row in enumerate(records)])
                    slot+=len(records)
            counts={split:dict(connection.execute("SELECT status,COUNT(*) FROM samples WHERE split=? GROUP BY status",(split,)))
                    for split in ("train","validation","test")}
            coverage = _image_coverage_summary(connection)
            summary={"index_version":INDEX_VERSION,"image_preprocessing_version":IMAGE_PREPROCESSING_VERSION,
                "source_kind":"synthetic_test_fixture" if synthetic else "official_fakeddit_multimodal",
                "image_root":str(image_root),"data_root":str(Path(data_root).resolve()),"seed":seed,
                "filename_mapping":"unique exact sample ID filename stem","official_splits_preserved":True,
                "family":"multimodal","cross_split_overlap_ids":0,"counts":counts,"skipped":dict(skipped),
                "image_files":dict(connection.execute("SELECT status,COUNT(*) FROM files GROUP BY status")),
                "image_file_bytes":dict(connection.execute("SELECT status,SUM(bytes) FROM files GROUP BY status")),
                "class_counts":{split:{str(label):n for label,n in connection.execute("SELECT label2,COUNT(*) FROM samples WHERE split=? AND status='ready' GROUP BY label2",(split,))}
                                for split in ("train","validation","test")},
                "six_class_counts":{split:{str(label):n for label,n in connection.execute("SELECT label6,COUNT(*) FROM samples WHERE split=? AND status='ready' GROUP BY label6",(split,))}
                                    for split in ("train","validation","test")},
                "tsv_sha256":{split:sources[f"multimodal/{split}"] for split in discovered["multimodal"]},
                "heldout_title_families":sorted(discovered),
                "heldout_guard_tsv_sha256":{key:value for key,value in sources.items() if key.endswith(("/validation","/test"))},
                "title_guard":"exact normalized input overlap; train/validation contradictory title groups removed; test same-title choices use inputs only",
                "image_guard":"exact SHA256, exact decoded RGB and bounded dHash near-duplicate components",
                "linked_guard":"transitive input-only linked/title/image components",
                "perceptual_guard":image_components,"component_guard":component_guard,
                "test_labels_used_for_preprocessing_decisions":False,
                "extraction_receipts":receipt_provenance,"extraction_inventory_crosscheck":receipt_inventory,
                "receipt_hash_reused_this_run":hash_reused,
                "decoded_this_run":decoded_this_run,"workers":workers,"elapsed_seconds":time.monotonic()-started,
                "availability":"infrastructure_index_only; never activates API models"}
            summary.update(coverage)
            connection.execute("INSERT INTO metadata VALUES('summary',?)",(json.dumps(summary),))
            connection.commit()
            progress(connection,"completed",True)
            if progress_path:
                from tools.check_image_archive import write_json
                write_json(progress_path,{"status":"completed","summary":summary})
            return summary
    finally:
        if receipt_connection:
            receipt_connection.close()


def read_index_summary(index_path: Path) -> dict:
    if Path(index_path).suffix.lower() not in {".sqlite", ".db"}:
        raise DatasetError("A completed SQLite index is required; archives are unsupported.")
    try:
        with closing(_readonly(Path(index_path))) as connection:
            row = connection.execute("SELECT value FROM metadata WHERE key='summary'").fetchone()
            if not row:
                raise DatasetError("Image index is incomplete; training is blocked.")
            summary = json.loads(row[0])
            if summary.get("index_version") != INDEX_VERSION:
                raise DatasetError("Unsupported image index version.")
            return summary
    except sqlite3.Error as exc:
        raise DatasetError("A completed extracted-image SQLite index is required.") from exc


class IndexedImageDataset(Dataset):
    def __init__(self, index_path: Path, split: str, *, task: str = "binary", modality: str = "image",
                 vocabulary: Vocabulary | None = None, image_size: int = 128, augmentation: bool = False,
                 seed: int = 42, limit: int | None = None):
        self.index_path = Path(index_path).resolve()
        self.split, self.task = canonical_split(split), canonical_task(task)
        if self.task not in {"binary", "six_class"} or modality not in {"image", "multimodal"}:
            raise ValueError("Use image/multimodal and binary/six_class.")
        if modality == "multimodal" and vocabulary is None:
            raise ValueError("Paired multimodal inputs require a training-fitted vocabulary.")
        if not 32 <= image_size <= 512:
            raise ValueError("image_size must be between 32 and 512.")
        if augmentation and self.split != "train":
            raise ValueError("Held-out augmentation is forbidden.")
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0):
            raise ValueError("limit must be positive or None.")
        self.summary = read_index_summary(self.index_path)
        self.image_root = Path(self.summary["image_root"]).resolve()
        self.modality, self.vocabulary = modality, vocabulary
        self.image_size, self.augmentation, self.seed, self.epoch = image_size, augmentation, seed, 0
        self._connection, self._pid = None, None
        with closing(_readonly(self.index_path)) as connection:
            count = connection.execute("SELECT COUNT(*) FROM ready_records WHERE split=?", (self.split,)).fetchone()[0]
        self.count = min(count, limit) if limit is not None else count

    def __len__(self):
        return self.count

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_connection"], state["_pid"] = None, None
        return state

    def _db(self):
        if self._connection is None or self._pid != os.getpid():
            self._connection = _readonly(self.index_path)
            self._pid = os.getpid()
        return self._connection

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection, self._pid = None, None

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def iter_texts(self):
        cursor = self._db().execute("SELECT s.clean_title FROM ready_records r JOIN samples s USING(sample_id) "
                                    "WHERE r.split=? AND r.slot<? ORDER BY r.slot", (self.split, self.count))
        while records := cursor.fetchmany(4096):
            yield from (row[0] for row in records)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        cursor = self._db().execute("SELECT sample_id FROM ready_records WHERE split=? AND slot<? ORDER BY slot", (self.split, self.count))
        for row in cursor:
            digest.update(row[0].encode() + b"\n")
        return digest.hexdigest()

    def __getitem__(self, position: int):
        if not 0 <= position < self.count:
            raise IndexError(position)
        row = self._db().execute("SELECT s.*,f.relative_path,f.bytes,f.mtime_ns FROM ready_records r "
                                  "JOIN samples s USING(sample_id) JOIN files f ON f.file_id=s.image_file_id "
                                  "WHERE r.split=? AND r.slot=?", (self.split, position)).fetchone()
        if row is None:
            return None
        path = self.image_root / row["relative_path"]
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(self.image_root):
                return None
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (row["bytes"], row["mtime_ns"]):
                return None
            item_seed = int.from_bytes(hashlib.sha256(f"{self.seed}:{self.epoch}:{row['sample_id']}".encode()).digest()[:8], "big")
            image = image_tensor(path, self.image_size, augment=self.augmentation, seed=item_seed)
            token_ids = torch.tensor(self.vocabulary.encode(row["clean_title"])[0], dtype=torch.long) if self.vocabulary is not None else None
            return {"images": image, "tokens": token_ids, "labels": row["label2"] if self.task == "binary" else row["label6"], "sample_id": row["sample_id"]}
        except (OSError, ValueError, Warning):
            return None


def collate_images(records):
    valid = [row for row in records if row is not None]
    if not valid:
        return None
    return {
        "images": torch.stack([row["images"] for row in valid]),
        "tokens": torch.stack([row["tokens"] for row in valid]) if valid[0]["tokens"] is not None else None,
        "labels": torch.tensor([row["labels"] for row in valid], dtype=torch.long),
        "sample_ids": [row["sample_id"] for row in valid],
        "skipped_count": len(records) - len(valid),
    }
