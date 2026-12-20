"""Portable entry point. Real published models; no training, downloads or tasks."""
from __future__ import annotations
import argparse
import ctypes
import json
import os
from pathlib import Path
import socket
import sys
import threading

ROOT = Path(__file__).resolve().parent

def configure():
    runtime = Path(os.environ.get('VERITY_LOCAL_RUNTIME_DIR', str(ROOT / '.runtime'))).resolve()
    runtime.mkdir(exist_ok=True)
    for key in ('TEMP', 'TMP', 'TMPDIR', 'TORCH_HOME', 'HF_HOME', 'XDG_CACHE_HOME', 'MPLCONFIGDIR'):
        target = runtime / 'cache' / key.lower()
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
        CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        VERITY_ARTIFACT_DIR=str(ROOT / 'platform' / 'artifacts'),
        FAKEDDIT_DATA_ROOT=str(runtime / 'no-datasets'))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / 'platform' / 'backend'))

def resources():
    if os.name == 'nt':
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                ('total', ctypes.c_ulonglong), ('available', ctypes.c_ulonglong),
                ('page_total', ctypes.c_ulonglong), ('page_available', ctypes.c_ulonglong),
                ('virtual_total', ctypes.c_ulonglong), ('virtual_available', ctypes.c_ulonglong),
                ('extended', ctypes.c_ulonglong)]
        value = Memory(); value.length = ctypes.sizeof(value)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            raise RuntimeError('Cannot verify available RAM')
        if value.available < 8 * 1024**3:
            raise RuntimeError('Close other applications: at least 8 GiB free RAM required')
        return {'available_ram_bytes': value.available, 'total_ram_bytes': value.total}
    raise RuntimeError('This reviewed launcher targets Windows')

def create_demo():
    from verify_package import verify
    verify()
    configure()
    resources()
    def expired():
        print('Model startup exceeded 120 seconds; stopping this demo only, without retry.', file=sys.stderr, flush=True)
        os._exit(31)
    deadline = threading.Timer(120, expired)
    deadline.daemon = True
    deadline.start()
    try:
        from app.main import create_app
        from app.inference import Predictor
        from app.media_inference import MediaPredictor
        artifacts = ROOT / 'platform' / 'artifacts'
        text, media = Predictor(artifacts), MediaPredictor(artifacts)
        for key in ('selected_model_id', 'selected_six_class_model_id'):
            chosen = text.registry[key]
            matches = [entry for entry in text.registry['models'] if entry['id'] == chosen and entry['status'] == 'ready']
            if len(matches) != 1: raise RuntimeError('Text default missing or ambiguous')
            text._load(matches[0])
        for modality, task in (('image', 'binary'), ('multimodal', 'binary'), ('multimodal', 'six_class')):
            identifier = media.default_id(modality, task)
            media._load(media._metadata(modality, identifier))
        return create_app(predictor=text, media_predictor=media, artifact_dir=artifacts,
            frontend_dir=ROOT / 'platform' / 'frontend' / 'dist')
    finally:
        deadline.cancel()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8104)
    parser.add_argument('--approve-local-start', action='store_true')
    args = parser.parse_args()
    if not args.approve_local_start:
        parser.error('Explicit --approve-local-start is required; this starts only the local demo')
    if not 1024 <= args.port <= 65535 or args.port in (8001, 8002, 8003, 8004, 8103):
        parser.error('Protected/application ports are forbidden; use 8104 or another unused high port')
    from verify_package import verify
    verify()
    configure()
    admission = resources()
    with socket.socket() as probe:
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind(('127.0.0.1', args.port))
    print(json.dumps({'admission': admission, 'url': f'http://127.0.0.1:{args.port}',
        'device': 'cpu', 'datasets_required': False}), flush=True)
    from network_policy import install
    install()
    import uvicorn
    # Single foreground process, no reload, no workers, no automatic restart.
    uvicorn.run(create_demo(), host='127.0.0.1', port=args.port,
        log_level='info', access_log=False, timeout_graceful_shutdown=10)

if __name__ == '__main__':
    main()
