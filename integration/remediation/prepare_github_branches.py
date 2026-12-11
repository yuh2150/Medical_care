"""Prepare local review commits only. Public push is a separate explicitly approved step."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRANCH = 'codex/assistant-ci-20261211'


def git(root, *args):
    result = subprocess.run(['git','-C',str(root),'-c','safe.directory='+root.as_posix(),*args],
        capture_output=True,text=True,check=True)
    return result.stdout.strip()


def check_secrets(root, files):
    values = []
    for directory in (ROOT / '.cache/care-staging',ROOT / '.cache/airflow-staging',ROOT / '.cache/rag-staging'):
        for path in directory.glob('*.env'):
            for line in path.read_text(encoding='utf-8').splitlines():
                if '=' in line:
                    name,value = line.split('=',1)
                    if re.search(r'(SECRET|PASSWORD|TOKEN|API_KEY)',name) and len(value) >= 20:
                        values.append(value)
    env = root / '.env'
    if env.is_file():
        for line in env.read_text(encoding='utf-8').splitlines():
            if '=' in line:
                name,value=line.split('=',1)
                value=value.strip().strip('"').strip("'")
                if re.search(r'(SECRET|PASSWORD|TOKEN|API_KEY)',name) and len(value)>=20:
                    values.append(value)
    for name in files:
        path=root/name
        if not path.is_file():
            continue
        data=path.read_text(encoding='utf-8',errors='ignore')
        if any(value in data for value in values):
            raise RuntimeError('A local secret matches candidate source file: '+name)
        if re.search(r'-----BEGIN (?:RSA )?PRIVATE KEY-----\s+[A-Za-z0-9+/=\s]{80,}-----END (?:RSA )?PRIVATE KEY-----', data):
            raise RuntimeError('Private key in candidate file: '+name)


def main():
    for name in ('medicalcare-core','medicalcare-client'):
        root=Path('D:/Project/MedicalCare')/name
        workflow=root/'.github/workflows/ci.yml'
        text=workflow.read_text(encoding='utf-8')
        text=text.replace('branches: [main]','branches: [main, master, "codex/**"]')
        if 'concurrency:' not in text:
            text=text.replace('jobs:\n','concurrency:\n  group: ${{ github.workflow }}-${{ github.ref }}\n  cancel-in-progress: true\njobs:\n',1)
        workflow.write_text(text,encoding='utf-8')
        changed=git(root,'diff','--name-only').splitlines()
        added=git(root,'ls-files','--others','--exclude-standard').splitlines()
        allowed=(['src/modules/appointments/appointments.service.ts',
            'src/modules/appointments/repositories/appointments.repository.ts',
            'src/modules/appointments/schemas/appointment.schema.ts',
            'src/modules/assistant/assistant.controller.ts','src/modules/assistant/assistant.service.spec.ts',
            'src/modules/assistant/assistant.service.ts','test/assistant.e2e-spec.ts','.github/workflows/ci.yml']
            if name=='medicalcare-core' else ['next.config.ts','src/components/pages/AIAssistantPage.tsx',
                'src/components/pages/AssistantToolsPanel.tsx','src/components/ui/ChatWidget.tsx','.github/workflows/ci.yml'])
        if set(changed+added)-set(allowed):
            raise RuntimeError('Unexpected changes; preserve them and review before publication')
        check_secrets(root,allowed)
        current=git(root,'branch','--show-current')
        if current!=BRANCH:
            git(root,'switch','-c',BRANCH)
        git(root,'add','--',*allowed)
        git(root,'-c','user.name=Codex','-c','user.email=codex@users.noreply.github.com',
            'commit','-m','fix: integrate gated care assistant and validate application CI')
        print(name+': local review commit '+BRANCH+' at '+git(root,'rev-parse','--short','HEAD')+'; not pushed')


if __name__=='__main__':
    main()
