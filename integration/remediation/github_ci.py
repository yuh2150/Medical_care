"""GitHub CI inspection using GCM credentials in memory only; no token is logged or persisted."""
import argparse
import json
import subprocess

import requests


def session():
    result = subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',
                            capture_output=True,text=True,check=True)
    credential = dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
    client = requests.Session()
    client.headers.update({'Authorization':'Bearer '+credential['password'],
        'Accept':'application/vnd.github+json','User-Agent':'MedicalCare-CI-validation',
        'X-GitHub-Api-Version':'2022-11-28'})
    return client


def get(client, path, **params):
    response = client.get('https://api.github.com/'+path,params=params,timeout=30)
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo')
    parser.add_argument('--branch')
    parser.add_argument('--run',type=int)
    parser.add_argument('--permissions',action='store_true')
    args = parser.parse_args()
    client = session()
    if args.permissions:
        print(json.dumps(get(client,f'repos/{args.repo}/actions/permissions')))
    elif args.run:
        data = get(client,f'repos/{args.repo}/actions/runs/{args.run}/jobs')
        print(json.dumps([{'name':job['name'],'status':job['status'],'conclusion':job['conclusion'],
            'url':job['html_url'],'steps':[{'name':step['name'],'conclusion':step.get('conclusion')}
                for step in job.get('steps',[])]} for job in data['jobs']],indent=2))
    else:
        data = get(client,f'repos/{args.repo}/actions/runs',branch=args.branch,per_page=10)
        print(json.dumps([{'id':run['id'],'name':run['name'],'status':run['status'],
            'conclusion':run['conclusion'],'head_sha':run['head_sha'],'url':run['html_url']}
            for run in data['workflow_runs']],indent=2))


if __name__ == '__main__':
    main()
