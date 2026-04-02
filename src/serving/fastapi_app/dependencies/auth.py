import os
from typing import Optional

from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
BEARER = HTTPBearer(auto_error=False)
INTERNAL_KEY_HEADER = APIKeyHeader(name="X-Internal-API-Key", auto_error=False)


def _validate_api_key(api_key: Optional[str]) -> bool:
    expected = os.getenv("API_KEY")
    if not expected:
        return True
    return api_key == expected


def _validate_jwt(token: Optional[str]) -> bool:
    secret = os.getenv("JWT_SECRET")
    if not secret:
        return True
    if not token:
        return False
    try:
        jwt.decode(token, secret, algorithms=[os.getenv("JWT_ALG", "HS256")])
        return True
    except JWTError:
        return False


def _validate_internal_key(api_key: Optional[str]) -> bool:
    expected = os.getenv("INTERNAL_API_KEY")
    if not expected:
        return True
    return api_key == expected


def auth_guard(
    api_key: Optional[str] = Security(API_KEY_HEADER),
    credentials: Optional[HTTPAuthorizationCredentials] = Security(BEARER),
):
    if not _validate_api_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    token = credentials.credentials if credentials else None
    if not _validate_jwt(token):
        raise HTTPException(status_code=401, detail="Invalid JWT")
    return True


def internal_auth_guard(
    api_key: Optional[str] = Security(INTERNAL_KEY_HEADER),
    credentials: Optional[HTTPAuthorizationCredentials] = Security(BEARER),
):
    if not _validate_internal_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid internal API key")
    token = credentials.credentials if credentials else None
    if not _validate_jwt(token):
        raise HTTPException(status_code=401, detail="Invalid JWT")
    return True
