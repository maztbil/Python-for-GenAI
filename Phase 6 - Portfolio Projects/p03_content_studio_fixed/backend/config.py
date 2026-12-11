import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# Project .env takes priority over ancestor .env files, but existing shell variables win.
for folder in (ROOT, *ROOT.parents):
    path = folder / '.env'
    if path.is_file():
        load_dotenv(path, override=False)

BASE_URL = os.getenv('CONTENT_LLM_BASE_URL') or os.getenv('OPENAI_BASE_URL') or 'https://api.llmsrelay.com/v1'
DEFAULT_MODEL = os.getenv('CONTENT_MODEL') or os.getenv('ANTHROPIC_MODEL') or 'claude-opus-5'

def api_key():
    key = os.getenv('CONTENT_LLM_API_KEY') or os.getenv('OPENAI_API_KEY') or os.getenv('ANTHROPIC_API_KEY')
    if not key:
        raise RuntimeError('Missing CONTENT_LLM_API_KEY or OPENAI_API_KEY in .env')
    return key

def available_models():
    from openai import OpenAI
    with OpenAI(api_key=api_key(), base_url=BASE_URL, timeout=20, max_retries=0) as client:
        ids = sorted({item.id for item in client.models.list().data})
    # Exclude obvious non-chat models; listing alone does not prove tool compatibility.
    return [m for m in ids if not any(x in m.lower() for x in ('embedding','whisper','tts','rerank','moderation','image','dall-e'))]

def safe_error(exc):
    # Avoid printing provider response bodies, which can contain credentials.
    status = getattr(exc, 'status_code', None)
    text = str(exc).lower()
    if 'unknown model' in text or 'model_not_found' in text:
        return 'Unknown model. Refresh model list and select a model available to your API key.'
    if status == 401 or 'authentication' in text or 'invalid_api_key' in text:
        return 'API authentication failed. Check your key and endpoint.'
    if status == 429 or 'rate limit' in text:
        return 'API rate limit or quota reached.'
    if 'timeout' in text or 'timed out' in text:
        return 'Provider request timed out.'
    if 'tool' in text and ('unsupported' in text or 'not support' in text):
        return 'The model or gateway may not support the requested tool format.'
    return f'{type(exc).__name__}' + (f' (HTTP {status})' if status else '') + '. Check provider compatibility and backend logs (do not share secrets).'
