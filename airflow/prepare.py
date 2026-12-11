"""Create isolated Airflow secrets without touching any application environment."""
import secrets
from pathlib import Path

from cryptography.fernet import Fernet

runtime = Path(__file__).resolve().parents[1] / '.cache/airflow-staging'
runtime.mkdir(parents=True, exist_ok=True)
path = runtime / 'runtime.env'
if path.exists():
    raise SystemExit('Airflow staging credentials already exist; reuse them.')
values = {'AIRFLOW_DB_PASSWORD': secrets.token_hex(32), 'AIRFLOW_FERNET_KEY': Fernet.generate_key().decode(),
          'AIRFLOW_WEB_SECRET': secrets.token_hex(32), 'AIRFLOW_ADMIN_PASSWORD': secrets.token_urlsafe(32)}
path.write_text(''.join(f'{key}={value}\n' for key, value in values.items()))
print('Generated ignored Airflow staging credentials.')
