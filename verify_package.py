"""Verify all sealed transfer files plus the unchanged model manifests."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRUSTED_REGISTRIES = {'registry.json': '47a4eebfa8207019020fb577a4d4c595f22a63dd465fee8d225f27d82935d53a', 'media_registry.json': 'b2df05a80630ea126d40f12ae151138976b8cf60d6caa55d4111364bb8fc43c7'}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def confined(relative):
    if not isinstance(relative, str) or Path(relative).anchor or '..' in Path(relative).parts:
        raise ValueError('Untrusted package path')
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f'Missing or unconfined package file: {relative}')
    cursor = ROOT / relative
    while cursor != ROOT:
        if cursor.is_symlink() or cursor.is_junction():
            raise ValueError('Linked package files are forbidden')
        cursor = cursor.parent
    return path

def verify():
    seal = json.loads((ROOT / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8-sig'))
    if seal.get('schema_version') != 1 or not isinstance(seal.get('files'), list) or not seal['files']:
        raise ValueError('Package manifest invalid')
    seen = set()
    for entry in seal['files']:
        relative = entry['path']
        if relative.casefold() in seen:
            raise ValueError('Duplicate package manifest path')
        seen.add(relative.casefold())
        path = confined(relative)
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'Package integrity failed: {relative}')
    artifacts = ROOT / 'platform' / 'artifacts'
    models = []
    for name, expected_registry in TRUSTED_REGISTRIES.items():
        registry_path = confined(f'platform/artifacts/{name}')
        if digest(registry_path) != expected_registry:
            raise ValueError('Trusted model registry verification failed')
        registry = json.loads(registry_path.read_text(encoding='utf-8-sig'))
        for model in registry['models']:
            for file, expected in model['files'].items():
                relative = (Path('platform/artifacts') / model['artifact_path'] / file).as_posix()
                if relative.casefold() not in seen or digest(confined(relative)) != expected:
                    raise ValueError('Original model manifest verification failed')
            models.append(model['id'])
    media = json.loads((artifacts / 'media_registry.json').read_text(encoding='utf-8-sig'))
    if media.get('selected_image_six_class_model_id') is not None:
        raise ValueError('Unapproved six-class image model')
    print(json.dumps({'package_files_verified': len(seen), 'model_entries_verified': len(models)}), flush=True)
    return models

if __name__ == '__main__':
    verify()
