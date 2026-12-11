"""Boot the real Full AI image offline with temporary credentials and no models/data mounts."""
import argparse
import json
import secrets
import subprocess
import tempfile
import time
import uuid
from pathlib import Path


def run(args, **kwargs):
    result = subprocess.run(args, capture_output=True, text=True, check=False, **kwargs)
    if result.returncode:
        raise RuntimeError('Full AI smoke operation failed; inspect sanitized container logs locally')
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default='medicalcare-full-ai:ci')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    name = 'medicalcare-full-ai-smoke-' + uuid.uuid4().hex[:12]
    env = {'ENVIRONMENT':'staging', 'API_KEY':secrets.token_urlsafe(32),
        'INTERNAL_API_KEY':secrets.token_urlsafe(32), 'DEV_AUTH_BYPASS':'false',
        'DATABASE_URL':'sqlite:////tmp/smoke.db', 'DATABASE_INIT_ON_STARTUP':'false',
        'MODEL_PRELOAD_ON_STARTUP':'false', 'MODEL_URI':'file:///tmp/no-approved-model',
        'S3_ENDPOINT_URL':'http://127.0.0.1:9', 'S3_ACCESS_KEY':'smoke-only',
        'S3_SECRET_KEY':secrets.token_urlsafe(32), 'QDRANT_URL':'http://127.0.0.1:9',
        'OTEL_TRACING_ENABLED':'false', 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
        'MEDICALCARE_TRAINING_ENABLED':'false','CARE_CLINICAL_ENABLED':'false',
        'ASSISTANT_CLINICAL_ENABLED':'false','MODEL_RELEASE_OPERATIONS_ENABLED':'false',
        'RAG_SYNTHETIC_DEMO_MODE':'false','AI08_SYNTHETIC_DEMO_ENABLED':'false',
        'RAG_KNOWLEDGE_CLASSIFICATION':'restricted','RAG_OUTBOUND_LLM_POLICY':'blocked'}
    with tempfile.TemporaryDirectory(prefix='medicalcare-smoke-') as folder:
        path = Path(folder) / 'smoke.env'
        path.write_text(''.join(f'{k}={v}\n' for k,v in env.items()),encoding='utf-8')
        run(['docker','run','--detach','--name',name,'--network','none','--env-file',str(path), args.image])
        try:
            for attempt in range(120):
                probe = subprocess.run(['docker','exec',name,'python','-c',
                    "import urllib.request; assert urllib.request.urlopen('http://127.0.0.1:8000/health/live',timeout=2).status==200"],
                    capture_output=True,text=True,check=False)
                if probe.returncode == 0:
                    break
                state = run(['docker','inspect','--format','{{.State.Running}}',name]).strip()
                if state != 'true' or attempt == 119:
                    # Logs cannot contain credentials from this smoke config; avoid any accidental raw dump nonetheless.
                    raise RuntimeError('Full AI container failed startup or liveness deadline')
                time.sleep(1)
            checks = run(['docker','exec','-i',name,'python','-'],input=r'''
import json,os,urllib.request,urllib.error
def request(path,method='GET',key=None,internal=False,payload=None):
    headers={'Content-Type':'application/json'}
    if key: headers['X-Internal-API-Key' if internal else 'X-API-Key']=key
    req=urllib.request.Request('http://127.0.0.1:8000'+path,method=method,headers=headers,
        data=json.dumps(payload or {}).encode() if method=='POST' else None)
    try:
        with urllib.request.urlopen(req,timeout=15) as r:
            raw=r.read()
            try: payload=json.loads(raw)
            except json.JSONDecodeError: payload=None
            return r.status,payload
    except urllib.error.HTTPError as e: return e.code,None
assert request('/health/live')[0]==200
assert request('/metrics')[0]==200
assert request('/v1/predict',method='POST')[0]==401
assert request('/train',method='POST',key=os.environ['API_KEY'])[0]==410
assert request('/internal/train',method='POST',key=os.environ['INTERNAL_API_KEY'],internal=True)[0]==503
assert request('/internal/models/promote',method='POST',key=os.environ['INTERNAL_API_KEY'],internal=True,
    payload={'model_name':'unapproved','model_version':'1'})[0]==503
status,_=request('/health/ready')
assert status==503, 'A model-less image must not claim model readiness'
schema=request('/openapi.json')[1]
assert all(p in schema['paths'] for p in ['/v1/rag/upload','/v1/agents/run','/v1/predict'])
import torch,torchvision
assert torch.version.cuda is None
assert os.getuid()!=0
print(json.dumps({'liveness':True,'metrics':True,'unauthenticated_inference_denied':True,
 'legacy_train_retired':True,'internal_train_disabled':True,'model_promotion_disabled':True,
 'missing_model_readiness':'503','full_api_routes_present':True,'non_root':True,
 'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.version.cuda,
 'training_executed':False,'clinical_enabled':False,'production_deployed':False}))
''')
            report = json.loads(checks.strip().splitlines()[-1])
            report['image_id'] = run(['docker','image','inspect','--format','{{.Id}}',args.image]).strip()
            if args.output:
                args.output.parent.mkdir(parents=True,exist_ok=True)
                args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
            print('Full AI image startup/auth/release-hold/CPU checks passed; no models loaded or training executed.')
        finally:
            run(['docker','rm','--force',name])


if __name__ == '__main__':
    main()
