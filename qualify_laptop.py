"""Local non-server qualification. Synthetic fixtures only; never scores a dataset."""
import argparse,base64,hashlib,importlib.metadata as metadata,json,os,platform,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def require(value,message):
 if not value:raise RuntimeError(message)
def report_destination(explicit=None):
 return explicit if explicit is not None else ROOT/'.runtime'/('LAPTOP_NONSERVER_RESULT_'+uuid.uuid4().hex+'.json')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--report',type=Path);args=parser.parse_args()
 from verify_package import verify
 verify()
 from portable_demo import configure,resources
 configure();admission=resources()
 from network_policy import install
 attempts=install()
 versions={}
 for line in (ROOT/'requirements-offline.lock').read_text().splitlines():
  if not line.strip() or line.startswith('#'):continue
  name,rest=line.split('==',1);expected=rest.split()[0]
  require(metadata.version(name)==expected,'Dependency version differs: '+name);versions[name]=expected
 import torch,torchvision
 require(torch.version.cuda is None and not torch.cuda.is_available() and torchvision.extension._has_ops(),'CPU runtime incompatibility')
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 from fastapi.testclient import TestClient
 from app.main import create_app
 app=create_app(artifact_dir=ROOT/'platform/artifacts',frontend_dir=ROOT/'platform/frontend/dist')
 fixtures=json.loads((ROOT/'EXPECTED_PREDICTIONS.json').read_text());image=base64.b64encode((ROOT/'samples/synthetic.png').read_bytes()).decode();results=[]
 with TestClient(app) as client:
  for fixture in fixtures:
   payload={'model_id':fixture['model_id']}
   if fixture['modality']!='image':payload['text']='The city council discussed the new public park today.'
   if fixture['modality']!='text':payload['image_base64']=image
   started=time.perf_counter();response=client.post('/api/predict/'+fixture['modality'],json=payload)
   require(response.status_code==200,'Prediction failed: '+fixture['workflow']);value=response.json()
   require(value['model_id']==fixture['model_id'],'Wrong model identity')
   require([p['label'] for p in value['probabilities']]==[p['label'] for p in fixture['probabilities']],'Class order changed')
   require(all(abs(a['probability']-b['probability'])<=1e-6 for a,b in zip(value['probabilities'],fixture['probabilities'])),'Predictions differ beyond1e-6 CPU tolerance')
   require(value['reliability']==fixture['reliability'],'Calibration/abstention changed')
   repeated=client.post('/api/predict/'+fixture['modality'],json=payload).json();require(repeated['probabilities']==value['probabilities'],'Nondeterministic repeat')
   results.append({'workflow':fixture['workflow'],'status':'PASS','model_id':fixture['model_id'],'elapsed_seconds':time.perf_counter()-started})
  unknown=client.post('/api/predict/text',json={'text':'zxqvsyntheticunseentoken','model_id':fixtures[1]['model_id']}).json()
  require(unknown['reliability']['abstain'] is True,'Vocabulary heuristic abstention missing')
  require(not any('unseen during training' in note for note in unknown.get('warnings',[])),'Unsupported training-absence warning persists')
  require(client.post('/api/predict/image',json={'image_base64':'%%%'}).status_code==422,'Invalid image input accepted')
  require(client.get('/api/evaluations/paired').json()['cohorts']['test']['sample_count']==6000,'Historical benchmark changed')
  require(client.get('/api/health').json()['text_available'] is True,'Health check failed')
 require(not attempts,'Unexpected blocked network attempt')
 report={'status':'NONSERVER_FIVE_WORKFLOW_PASS','Python':platform.python_version(),'dependencies':versions,'workflows':results,'available_ram_bytes':admission['available_ram_bytes'],'GPU_required':False,'datasets_required':False,'server_started':False,'actual_laptop_browser_acceptance':'PENDING_MANUAL_BROWSER_CHECK','probability_tolerance':1e-6}
 target=report_destination(args.report);target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({'status':report['status'],'workflows':5,'dependencies':len(versions),'server_started':False,'report':str(target)}))
if __name__=='__main__':main()
