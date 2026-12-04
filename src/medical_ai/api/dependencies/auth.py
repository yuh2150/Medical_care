from __future__ import annotations

import hmac
import os
from dataclasses import dataclass
from functools import lru_cache

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
BEARER = HTTPBearer(auto_error=False)
INTERNAL_KEY_HEADER = APIKeyHeader(name="X-Internal-API-Key", auto_error=False)

_PRODUCTION_ENVIRONMENTS = {"prod", "production", "staging"}


def _as_bool(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


@dataclass(frozen=True)
class AuthSettings:
    environment: str
    api_key: str | None
    internal_api_key: str | None
    jwt_secret: str | None
    jwt_alg: str
    dev_auth_bypass: bool
    jwt_issuer: str | None = None
    jwt_audience: str | None = None

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() in _PRODUCTION_ENVIRONMENTS

    @classmethod
    def from_env(cls) -> AuthSettings:
        return cls(
            environment=os.getenv("ENVIRONMENT", os.getenv("APP_ENV", "local")),
            api_key=os.getenv("API_KEY") or None,
            internal_api_key=os.getenv("INTERNAL_API_KEY") or None,
            jwt_secret=os.getenv("JWT_SECRET") or None,
            jwt_alg=os.getenv("JWT_ALG", "HS256"),
            dev_auth_bypass=_as_bool(os.getenv("DEV_AUTH_BYPASS")),
            jwt_issuer=os.getenv("JWT_ISSUER") or None,
            jwt_audience=os.getenv("JWT_AUDIENCE") or None,
        )

    def validate_startup(self) -> None:
        if self.is_production and self.dev_auth_bypass:
            raise RuntimeError("DEV_AUTH_BYPASS must not be enabled in staging or production.")
        if self.jwt_secret and (not self.jwt_issuer or not self.jwt_audience):
            raise RuntimeError("JWT_ISSUER and JWT_AUDIENCE are required when JWT_SECRET is configured.")
        if self.is_production and self.api_key and self.internal_api_key and hmac.compare_digest(self.api_key, self.internal_api_key):
            raise RuntimeError("API_KEY and INTERNAL_API_KEY must be different.")
        if not self.is_production:
            return
        missing = []
        if not self.api_key:
            missing.append("API_KEY")
        if not self.internal_api_key:
            missing.append("INTERNAL_API_KEY")
        if missing:
            raise RuntimeError(f"Missing required production authentication settings: {', '.join(missing)}")


@lru_cache(maxsize=1)
def get_auth_settings() -> AuthSettings:
    return AuthSettings.from_env()


def validate_auth_settings() -> AuthSettings:
    settings = get_auth_settings()
    settings.validate_startup()
    return settings


def _validate_api_key(api_key: str | None, settings: AuthSettings) -> bool:
    return bool(api_key and settings.api_key and hmac.compare_digest(api_key, settings.api_key))


@dataclass(frozen=True)
class Principal:
    subject: str
    tenant_id: str
    roles: frozenset[str]
    scopes: frozenset[str]
    internal: bool = False
    credential_type: str = "jwt"


def _jwt_principal(token: str | None, settings: AuthSettings) -> Principal | None:
    if not token or not settings.jwt_secret or not settings.jwt_issuer or not settings.jwt_audience:
        return None
    try:
        claims = jwt.decode(
            token, settings.jwt_secret, algorithms=[settings.jwt_alg],
            issuer=settings.jwt_issuer, audience=settings.jwt_audience,
            options={"require_exp": True, "require_sub": True, "require_iss": True, "require_aud": True},
        )
        subject, tenant = claims.get("sub"), claims.get("tenant_id")
        roles, scopes = claims.get("roles", []), claims.get("scope", "")
        if not isinstance(subject, str) or not subject.strip() or not isinstance(tenant, str) or not tenant.strip():
            return None
        if not isinstance(roles, list) or not all(isinstance(role, str) for role in roles):
            return None
        if not isinstance(scopes, str):
            return None
        return Principal(subject, tenant, frozenset(roles), frozenset(scopes.split()))
    except (JWTError, ValueError, TypeError):
        return None


def _validate_internal_key(api_key: str | None, settings: AuthSettings) -> bool:
    return bool(api_key and settings.internal_api_key and hmac.compare_digest(api_key, settings.internal_api_key))


def auth_guard(
    api_key: str | None = Security(API_KEY_HEADER),
    credentials: HTTPAuthorizationCredentials | None = Security(BEARER),
):
    settings = get_auth_settings()
    if settings.dev_auth_bypass and not settings.is_production:
        return Principal(
            "dev", "default", frozenset({"clinical_user"}),
            frozenset({"rag:read", "ml:infer", "web:search", "patient:read", "appointments:read"}),
            credential_type="dev",
        )
    token = credentials.credentials if credentials else None
    if _validate_api_key(api_key, settings):
        return Principal("legacy-api-key", "default", frozenset({"clinical_user"}), frozenset({"rag:read", "ml:infer", "web:search"}), credential_type="api_key")
    principal = _jwt_principal(token, settings)
    if principal:
        return principal
    raise HTTPException(status_code=401, detail="Authentication required")


def internal_auth_guard(
    api_key: str | None = Security(INTERNAL_KEY_HEADER),
    credentials: HTTPAuthorizationCredentials | None = Security(BEARER),
):
    settings = get_auth_settings()
    if settings.dev_auth_bypass and not settings.is_production:
        return Principal(
            "dev-service", "default", frozenset({"service"}),
            frozenset({
                "internal:write", "rag:read", "ml:infer", "web:search", "patient:read",
                "appointments:read",
            }), True, "dev",
        )
    token = credentials.credentials if credentials else None
    if _validate_internal_key(api_key, settings):
        return Principal(
            "internal-api-key", "default", frozenset({"service"}),
            frozenset({
                "internal:write", "tenant:all", "rag:read", "ml:infer", "web:search",
                "patient:read", "appointments:read",
            }), True, "internal_key",
        )
    principal = _jwt_principal(token, settings)
    if principal and principal.roles.intersection({"service", "admin"}) and "internal:write" in principal.scopes:
        return Principal(principal.subject, principal.tenant_id, principal.roles, principal.scopes, True)
    raise HTTPException(status_code=401, detail="Internal authentication required")


def require_scope(principal: Principal, scope: str) -> None:
    if scope not in principal.scopes:
        raise HTTPException(status_code=403, detail="Insufficient scope")


def require_role(principal: Principal, allowed: set[str]) -> None:
    if not principal.roles.intersection(allowed):
        raise HTTPException(status_code=403, detail="Role is not allowed")


def require_personal_identity(principal: Principal) -> None:
    if principal.credential_type not in {"jwt", "dev"}:
        raise HTTPException(status_code=403, detail="A personal JWT is required for jobs")


def require_tenant(principal: Principal, tenant_id: str) -> None:
    if tenant_id != principal.tenant_id and not (principal.internal and "tenant:all" in principal.scopes):
        raise HTTPException(status_code=403, detail="Tenant access denied")
