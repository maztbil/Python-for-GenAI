import os

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Security(API_KEY_HEADER)) -> str:
    if api_key is None:
        raise HTTPException(status_code=403, detail="Missing X-API-Key header")
    valid_keys = {key.strip() for key in os.environ.get("API_KEYS", "dev-key-123").split(",")}
    if not api_key or api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key
