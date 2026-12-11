"""Generate local-only staging credentials and CA. Never read application .env files."""

import json
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parents[2]
runtime = ROOT / ".cache/care-staging"
runtime.mkdir(parents=True, exist_ok=True)
env = runtime / "runtime.env"
if env.exists():
    raise SystemExit("Staging credentials already exist; reuse them rather than rotating state keys silently.")
tls = runtime / "tls"
tls.mkdir(exist_ok=True)
now = datetime.now(UTC)
ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "MedicalCare isolated staging CA")])
ca = (
    x509.CertificateBuilder()
    .subject_name(ca_name)
    .issuer_name(ca_name)
    .public_key(ca_key.public_key())
    .serial_number(x509.random_serial_number())
    .not_valid_before(now - timedelta(minutes=5))
    .not_valid_after(now + timedelta(days=30))
    .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
    .sign(ca_key, hashes.SHA256())
)
key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
server = (
    x509.CertificateBuilder()
    .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "core.internal")]))
    .issuer_name(ca_name)
    .public_key(key.public_key())
    .serial_number(x509.random_serial_number())
    .not_valid_before(now - timedelta(minutes=5))
    .not_valid_after(now + timedelta(days=14))
    .add_extension(
        x509.SubjectAlternativeName([x509.DNSName(n) for n in ("core.internal", "care.internal", "localhost")]),
        critical=False,
    )
    .sign(ca_key, hashes.SHA256())
)
(tls / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
(tls / "server.pem").write_bytes(server.public_bytes(serialization.Encoding.PEM))
(tls / "server-key.pem").write_bytes(
    key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
)
values = {
    "CORE_SOURCE_ROOT": str(Path(r"D:\Project\MedicalCare\medicalcare-core")).replace("\\", "/"),
    "CLIENT_SOURCE_ROOT": str(Path(r"D:\Project\MedicalCare\medicalcare-client")).replace("\\", "/"),
    "STAGING_RUNTIME_DIR": runtime.as_posix(),
    "STAGING_ACCESS_SECRET": secrets.token_hex(48),
    "STAGING_REFRESH_SECRET": secrets.token_hex(48),
    "STAGING_STATE_KEY": Fernet.generate_key().decode(),
    "STAGING_FIXTURE_PASSWORD": secrets.token_urlsafe(24) + "Aa1!",
}
env.write_text("\n".join(f"{k}={v}" for k, v in values.items()) + "\n", encoding="utf-8")
(runtime / "scope.json").write_text(
    json.dumps(
        {
            "project": "medicalcare-staging",
            "database": "medicalcare_staging",
            "clinical_enabled": False,
            "training_enabled": False,
        }
    ),
    encoding="utf-8",
)
print("Prepared isolated staging credentials and TLS CA; no credentials printed.")
