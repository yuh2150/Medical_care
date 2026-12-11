"""Execute the exact lint/compile/test Docker commands declared by CI, with networking disabled."""
import json
import re
import shlex
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STEPS = {'Lint Python in the locked Linux image', 'Compile and import smoke tests',
         'Full test suite in Linux CPU image (no training or model downloads)'}


def main():
    workflow = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text(encoding='utf-8-sig'))
    results = []
    log = ROOT / '.cache/full-ai-linux-ci.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('w',encoding='utf-8') as output:
        for step in workflow['jobs']['lint-test']['steps']:
            if step.get('name') not in STEPS:
                continue
            output.write('\nSTEP: '+step['name']+'\n')
            output.flush()
            for command in step['run'].splitlines():
                args = shlex.split(command)
                if not args:
                    continue
                if args[:3] != ['docker','run','--rm'] or '--network' not in args or args[args.index('--network')+1] != 'none':
                    raise RuntimeError('CI validation commands must be isolated Docker runs')
                process = subprocess.run(args,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=False)
                if process.returncode:
                    raise SystemExit('Linux CI step failed: '+step['name']+'; inspect .cache/full-ai-linux-ci.log')
            results.append({'step':step['name'],'status':'passed'})
            print('Passed: '+step['name'],flush=True)
    text = log.read_text(encoding='utf-8')
    summary = re.search(r'(\d+) passed, (\d+) skipped',text)
    report = {'steps':results,'github_hosted':False,'production_deployed':False}
    if summary:
        report['pytest']={'passed':int(summary[1]),'skipped':int(summary[2])}
    (ROOT / 'integration/remediation/evidence/full-ai-linux-ci-results.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
