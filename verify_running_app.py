"""Real localhost HTTP acceptance. Synthetic inputs only; no model training or dataset scoring."""
from pathlib import Path
import base64,hashlib,io,json,math,time,uuid
ROOT=Path(__file__).resolve().parent
ART=ROOT/'platform/artifacts'
OUT=ROOT/'.runtime'/('HTTP_ACCEPTANCE_'+uuid.uuid4().hex)
TEXT='The city council discussed the new public park today.'
EXPECTED={item['workflow']:item['model_id'] for item in json.loads((ROOT/'EXPECTED_PREDICTIONS.json').read_text())}
def require(value,message):
 if not value:raise RuntimeError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(name,value):
 with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def http_acceptance():
    import httpx
    import numpy as np
    from PIL import Image
    client = httpx.Client(base_url='http://127.0.0.1:8104', trust_env=False, timeout=30)
    cases, predictions = [], []
    def case(name, function):
        try:
            value = function()
            cases.append({'name': name, 'passed': True})
            write('HTTP_PROGRESS_' + str(len(cases)) + '.json', cases[-1])
            return value
        except Exception as error:
            cases.append({'name': name, 'passed': False, 'error': str(error)})
            write('HTTP_FAILURE.json', {'cases': cases, 'predictions': predictions})
            raise
    def get(path):
        response = client.get(path)
        require(response.status_code == 200, 'GET failed: ' + path)
        return response
    def run_request(workflow, payload, format=None):
        modality = 'text' if workflow.endswith('text') else 'image' if workflow == 'binary_image' else 'multimodal'
        start = time.perf_counter()
        response = client.post('/api/predict/' + modality, json=payload)
        elapsed = time.perf_counter() - start
        require(response.status_code == 200, 'Prediction HTTP status: ' + str(response.status_code))
        value = response.json()
        require(value['model_id'] == EXPECTED[workflow], 'Incorrect model identity')
        task = 'six_class' if workflow.startswith('six_class') else 'binary'
        labels = ['Fake', 'True'] if task == 'binary' else ['True', 'Satire / parody', 'False connection', 'Imposter content', 'Manipulated content', 'Misleading content']
        require(value['task'] == task and [p['label'] for p in value['probabilities']] == labels, 'Class order mismatch')
        require(abs(sum(p['probability'] for p in value['probabilities']) - 1) < 1e-6, 'Probability normalization failure')
        require(all(math.isfinite(p['probability']) and 0 <= p['probability'] <= 1 for p in value['probabilities']), 'Invalid probability')
        registry = read(ART / ('registry.json' if modality == 'text' else 'media_registry.json'))
        entry = next(x for x in registry['models'] if x['id'] == EXPECTED[workflow])
        reliability = value['reliability']
        require(reliability['temperature'] == entry['calibration']['temperature'], 'Calibration identity mismatch')
        if modality != 'text':
            threshold = entry['calibration']['selective']['by_class'][str(value['label_id'])]['threshold']
            require(reliability['threshold'] == threshold, 'Threshold identity mismatch')
            require(reliability['abstain'] == (threshold is None or value['model_score'] < threshold or reliability['status'] == 'unfamiliar_input'), 'Incorrect abstention')
        predictions.append({'workflow': workflow, 'format': format, 'HTTP_seconds': elapsed, 'response': value})
        return value
    try:
        health = case('health_all_modalities', lambda: get('/api/health').json())
        require(all(health[k] is True for k in ('text_available', 'image_available', 'multimodal_available')), 'Health reports unavailable workflow')
        registry = case('live_registry', lambda: get('/api/models').json())
        require([registry[k] for k in ('selected_model_id', 'selected_six_class_model_id', 'selected_image_model_id', 'selected_multimodal_model_id', 'selected_multimodal_six_class_model_id')] == list(EXPECTED.values()), 'Live selected defaults mismatch')
        require(registry['selected_image_six_class_model_id'] is None, 'Unqualified six-class image enabled')
        frontend = {item['path'].removeprefix('platform/frontend/dist/'):item['sha256'] for item in read(ROOT/'PACKAGE_MANIFEST.json')['files'] if item['path'].startswith('platform/frontend/dist/')}
        checked_assets = {path: digest for path, digest in frontend.items() if path == 'index.html' or path.endswith(('.js', '.css'))}
        require(len(checked_assets) == 3 and {Path(path).suffix for path in checked_assets} == {'.html', '.js', '.css'}, 'Expected exactly one HTML, JS and CSS acceptance asset')
        for path,digest in checked_assets.items():
            response = case('served_hash_' + path, lambda path=path: get('/' if path == 'index.html' else '/' + path))
            require(hashlib.sha256(response.content).hexdigest() == digest, 'Served frontend differs')
        benchmark = case('historical_saved_benchmark', lambda: get('/api/evaluations/paired').json())
        require(benchmark['cohorts']['test']['sample_count'] == 6000, 'Historical count altered')
        require(not any(x['id'] == EXPECTED['binary_image'] for x in benchmark['tasks']['binary']['models']), 'Historical report relabeled')
        case('analytics_saved_aggregate', lambda: get('/api/analytics'))
        case('capabilities', lambda: get('/api/capabilities'))
        arr = np.zeros((83, 121, 3), dtype=np.uint8)
        arr[:, :, 0] = np.arange(121, dtype=np.uint8)[None, :] * 2
        arr[:, :, 1] = np.arange(83, dtype=np.uint8)[:, None] * 3
        arr[:, :, 2] = 113
        image = Image.fromarray(arr)
        fixtures = {}
        for fmt in ('PNG', 'JPEG', 'WEBP'):
            buffer = io.BytesIO()
            image.save(buffer, format=fmt)
            fixtures[fmt] = base64.b64encode(buffer.getvalue()).decode()
            path = OUT / ('synthetic.' + fmt.lower())
            with path.open('xb') as stream:
                stream.write(buffer.getvalue())
        with (OUT / 'corrupt.png').open('xb') as stream:
            stream.write(b'\x89PNG\r\n\x1a\nbroken')
        for workflow in ('binary_text', 'six_class_text'):
            payload = {'text': TEXT, 'model_id': EXPECTED[workflow]}
            first = case(workflow, lambda: run_request(workflow, payload))
            second = case(workflow + '_repeat', lambda: run_request(workflow, payload))
            require(first['probabilities'] == second['probabilities'] and first['reliability'] == second['reliability'], 'Nondeterministic text output')
        for workflow in ('binary_image', 'binary_fusion', 'six_class_fusion'):
            for fmt, image64 in fixtures.items():
                payload = {'image_base64': image64, 'model_id': EXPECTED[workflow]}
                if workflow != 'binary_image':
                    payload['text'] = TEXT
                first = case(workflow + '_' + fmt, lambda: run_request(workflow, payload, fmt))
                if fmt == 'PNG':
                    second = case(workflow + '_repeat', lambda: run_request(workflow, payload, fmt))
                    require(first['probabilities'] == second['probabilities'] and first['reliability'] == second['reliability'], 'Nondeterministic media output')
        oov = case('OOV_safe_abstention', lambda: run_request('binary_text', {'text': 'zxqvsyntheticunseentoken'}))
        require(oov['reliability']['abstain'] is True, 'OOV did not abstain')
        invalid = [
            ('blank_text', 'text', {'text': '   '}, (422,)),
            ('numeric_text', 'text', {'text': 123}, (422,)),
            ('oversized_text', 'text', {'text': 'a' * 12001}, (422,)),
            ('invalid_base64', 'image', {'image_base64': '%%%'}, (422,)),
            ('corrupt_image', 'image', {'image_base64': base64.b64encode(b'\x89PNG\r\n\x1a\nbroken').decode()}, (400,)),
            ('oversized_image', 'image', {'image_base64': base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'x' * (4 * 1024**2)).decode()}, (422,)),
            ('unknown_model', 'text', {'text': TEXT, 'model_id': 'not-a-model'}, (400,)),
            ('fusion_missing_text', 'multimodal', {'image_base64': fixtures['PNG']}, (422,)),
        ]
        for name, endpoint, payload, expected in invalid:
            def reject(endpoint=endpoint, payload=payload, expected=expected):
                response = client.post('/api/predict/' + endpoint, json=payload)
                require(response.status_code in expected, 'Unexpected invalid-input status: ' + str(response.status_code))
                return response.status_code
            case(name, reject)
        def oversized_body():
            response = client.post('/api/predict/text', content=b'x' * (6 * 1024**2 + 1), headers={'Content-Type': 'application/json'})
            require(response.status_code == 413, 'Oversized body not rejected')
        case('bounded_request_body', oversized_body)
        case('recovery_after_invalid_inputs', lambda: run_request('binary_text', {'text': TEXT}))
        write('HTTP_RESULTS.json', {'passed': len(cases), 'failed': 0, 'skipped': 0, 'cases': cases,
                                    'predictions': predictions, 'workflows': {key: 'PASS' for key in EXPECTED},
                                    'fixtures': 'Synthetic gradient, no dataset examples or held-out scoring'})
        print(json.dumps({'passed': len(cases), 'failed': 0, 'workflows': 5, 'predictions': len(predictions)}))
    finally:
        client.close()
if __name__=='__main__':
 from verify_package import verify
 verify()
 from network_policy import install
 blocked=install()
 OUT.mkdir(parents=True,exist_ok=False)
 http_acceptance()
 require(not blocked,'Unexpected prohibited network attempt')
 print('Live HTTP evidence: '+str(OUT/'HTTP_RESULTS.json'))
