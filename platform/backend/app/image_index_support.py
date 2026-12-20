"""Disk-backed image signatures and input-only connected components."""
from __future__ import annotations
from array import array
import hashlib
import json
import struct

import numpy as np


def image_signatures(image):
    """Exact decoded RGB plus 64-bit difference hash; no labels are inspected."""
    digest=hashlib.sha256(struct.pack('<II',image.width,image.height))
    for top in range(0,image.height,32):
        digest.update(image.crop((0,top,image.width,min(image.height,top+32))).tobytes())
    small=np.asarray(image.convert('L').resize((9,8)),dtype=np.int16)
    bits=(small[:,1:]>small[:,:-1]).reshape(-1)
    dhash=sum(int(bit)<<i for i,bit in enumerate(bits))
    # Uniform/near-uniform hashes are weak evidence and otherwise create huge
    # buckets that group unrelated solid-color images.
    useful=3<dhash.bit_count()<61
    return digest.hexdigest(),f'{dhash:016x}',useful


class UnionFind:
    def __init__(self,size=0):
        self.parent=array('I',range(size))

    def append(self):
        index=len(self.parent)
        self.parent.append(index)
        return index

    def find(self,index):
        while self.parent[index]!=index:
            self.parent[index]=self.parent[self.parent[index]]
            index=self.parent[index]
        return index

    def union(self,left,right):
        left,right=self.find(left),self.find(right)
        if left!=right:
            self.parent[max(left,right)]=min(left,right)


def _perceptual_candidates(db, bands, candidate_cap):
    """Return the same smallest IDs using bounded covering-index prefixes.

    Any ID among the first cap+1 in the full four-band union is among the
    first cap+1 of at least one matching band. Reading those four prefixes
    preserves the old global ID ordering and cap-hit decision without sorting
    an entire low-information bucket. Bands contain only existing file IDs:
    build_image_components rebuilds them from its verified file cursor.
    """
    ids=set()
    for band,value in bands:
        ids.update(row[0] for row in db.execute(
            'SELECT file_id FROM perceptual_bands WHERE band=? AND value=? '
            'ORDER BY file_id LIMIT ?', (band,value,candidate_cap+1)))
    ordered=sorted(ids)[:candidate_cap+1]
    capped=len(ordered)>candidate_cap
    selected=ordered[:candidate_cap]
    if not selected:
        return [],capped
    marks=','.join('?' for _ in selected)
    candidates=db.execute(f'SELECT file_id,dhash FROM files WHERE file_id IN ({marks}) ORDER BY file_id',selected).fetchall()
    return candidates,capped


def build_image_components(db, *, distance=3, candidate_cap=512):
    maximum=db.execute('SELECT COALESCE(MAX(file_id),0) FROM files').fetchone()[0]
    groups=UnionFind(maximum+1)
    statistics={'dhash_bits':64,'hamming_threshold':distance,'band_bits':16,'bands':4,
                'candidate_cap':candidate_cap,'near_candidate_cap_hits':0,'near_comparisons':0,
                'near_match_edges':0,'low_information_dhash_files':0,'exact_byte_edges':0,'exact_rgb_edges':0}
    for column,key in [('sha256','exact_byte_edges'),('rgb_sha256','exact_rgb_edges')]:
        previous_signature=previous_id=None
        for fid,value in db.execute(f'SELECT file_id,{column} FROM files WHERE status=? ORDER BY {column},file_id',('verified',)):
            if value==previous_signature:
                groups.union(fid,previous_id)
                statistics[key]+=1
            else:
                previous_signature,previous_id=value,fid
    db.execute('DELETE FROM perceptual_bands')
    # Exact useful dHash duplicates bypass candidate caps and form one group.
    previous_signature=previous_id=None
    for fid,value,useful in db.execute('SELECT file_id,dhash,dhash_useful FROM files WHERE status=? ORDER BY dhash,file_id',('verified',)):
        if not useful:
            statistics['low_information_dhash_files']+=1
            continue
        if value==previous_signature:
            groups.union(fid,previous_id)
        else:
            previous_signature,previous_id=value,fid
    for fid,value,useful in db.execute('SELECT file_id,dhash,dhash_useful FROM files WHERE status=? ORDER BY file_id',('verified',)):
        if not useful:
            continue
        number=int(value,16)
        bands=[(i,(number>>(16*i))&65535) for i in range(4)]
        candidates,capped=_perceptual_candidates(db,bands,candidate_cap)
        if capped:
            statistics['near_candidate_cap_hits']+=1
        for other,signature in candidates:
            statistics['near_comparisons']+=1
            if (number^int(signature,16)).bit_count()<=distance:
                groups.union(fid,other)
                statistics['near_match_edges']+=1
        db.executemany('INSERT INTO perceptual_bands VALUES(?,?,?)',[(fid,band,value) for band,value in bands])
    db.executemany('UPDATE files SET component_id=? WHERE file_id=?',
                  ((groups.find(fid),fid) for (fid,) in db.execute('SELECT file_id FROM files WHERE status=?',('verified',))))
    statistics['verified_image_components']=db.execute('SELECT COUNT(DISTINCT component_id) FROM files WHERE status=?',('verified',)).fetchone()[0]
    statistics['limits']='dHash is heuristic and can overgroup content; low-information hashes skip perceptual matching; capped buckets can miss near pairs; no complete event/source independence guarantee'
    return statistics


def apply_input_components(db):
    """Group titles, linked submissions and recognized image similarity transitively."""
    nodes={}
    graph=UnionFind()
    def node(identifier):
        if identifier not in nodes:
            nodes[identifier]=graph.append()
        return nodes[identifier]
    for (sid,) in db.execute('SELECT sample_id FROM input_samples ORDER BY sample_id'):
        node(sid)
    for sid,linked in db.execute("SELECT sample_id,linked_id FROM input_samples WHERE linked_id!=''"):
        graph.union(node(sid),node(linked))
    for sql in ["SELECT title_hash,sample_id FROM input_samples WHERE title_hash!='' ORDER BY title_hash,sample_id",
                "SELECT f.component_id,i.sample_id FROM input_samples i JOIN files f ON f.file_id=i.image_file_id "
                "WHERE f.status='verified' ORDER BY f.component_id,i.sample_id"]:
        previous_key=previous_node=None
        for key,sid in db.execute(sql):
            current=node(sid)
            if key==previous_key:
                graph.union(current,previous_node)
            else:
                previous_key,previous_node=key,current
    db.executemany('UPDATE input_samples SET component_id=? WHERE sample_id=?',
                  ((graph.find(index),sid) for sid,index in nodes.items()))
    db.execute('UPDATE samples SET component_id=(SELECT component_id FROM input_samples i WHERE i.sample_id=samples.sample_id)')
    # Input-only split priority. No target is read in any component decision,
    # including held-out records whose labels/text were invalid for training.
    db.execute("UPDATE samples AS a SET status='excluded_component_overlap' WHERE status='ready' AND EXISTS "
               "(SELECT 1 FROM input_samples b WHERE b.component_id=a.component_id AND "
               "((a.split='train' AND b.split IN ('validation','test')) OR (a.split='validation' AND b.split='test')))")
    db.execute("UPDATE samples AS a SET status='excluded_duplicate_component' WHERE status='ready' AND EXISTS "
               "(SELECT 1 FROM samples b WHERE b.status='ready' AND b.split=a.split AND b.component_id=a.component_id AND b.sample_id<a.sample_id)")
    return {'input_nodes':len(nodes),'components':len({graph.find(i) for i in range(len(graph.parent))}),
            'policy':'Input-only transitive title/link/exact-byte/decoded-RGB/perceptual groups; test > validation > training; minimum eligible sample ID per same-split component',
            'test_label_decisions':False}
