"""Website translation; no heavy imports unless local NLLB is explicitly enabled."""
import csv
import hashlib
import html
import logging
import os
import re
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from threading import Lock
import requests
from src.preprocess import script_info

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)
# Human-authored translations of the four built-in UI examples, not model outputs.
EXAMPLES = {
    'global warming ka drama band karo 😂': 'Stop the drama about global warming 😂',
    'जलवायु परिवर्तन को नज़रअंदाज़ नहीं कर सकते।': 'We cannot ignore climate change.',
    'yaar garmi badh rahi hai, climate action zaroori hai': 'The heat is increasing, my friend; climate action is necessary.',
    'জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা।': 'Climate change is a serious problem.',
}

def _key(text):
    return unicodedata.normalize('NFC', ' '.join(text.split()))

@lru_cache(maxsize=1)
def _dataset_cache():
    folder = ROOT / 'data' / 'processed'
    try:
        with (folder / 'translations.csv').open(encoding='utf-8', newline='') as f:
            values = {r['text_sha256']: r['translation'].strip() for r in csv.DictReader(f)
                      if r['status'] == 'ok' and r['translation'].strip()}
        with (folder / 'dataset.csv').open(encoding='utf-8', newline='') as f:
            return {_key(r['text']): values[h] for r in csv.DictReader(f)
                    if (h := hashlib.sha256(r['text'].encode()).hexdigest()) in values}
    except (OSError, KeyError):
        LOG.warning('Dataset translation cache unavailable')
        return {}


def _google_cloud(text, key):
    r = requests.post('https://translation.googleapis.com/language/translate/v2',
                      headers={'x-goog-api-key': key},
                      json={'q': text, 'target': 'en', 'format': 'text'}, timeout=(4, 12))
    r.raise_for_status()
    return html.unescape(r.json()['data']['translations'][0]['translatedText']).strip()


def _chunks(text, max_bytes=480):
    # Split long input by whitespace, and oversized tokens by Unicode character.
    current = ''
    for word in text.split():
        candidate = (current + ' ' + word).strip()
        if len(candidate.encode('utf-8')) <= max_bytes:
            current = candidate
            continue
        if current:
            yield current
        current = ''
        for ch in word:
            if len((current + ch).encode('utf-8')) > max_bytes:
                yield current
                current = ''
            current += ch
    if current:
        yield current


def _mymemory(text):
    lang, _ = script_info(text)
    if lang.startswith('Hindi'):
        source = 'hi'
    elif lang.startswith('Bengali'):
        source = 'bn'
    else:
        return None  # do not guess English or a source for ambiguous Roman input
    deadline = time.monotonic() + 20
    output = []
    for chunk in _chunks(text):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        r = requests.get('https://api.mymemory.translated.net/get',
                         params={'q': chunk, 'langpair': source + '|en'},
                         timeout=(min(3, remaining), min(7, remaining)))
        r.raise_for_status()
        data = r.json()
        if str(data.get('responseStatus')) != '200':
            return None
        value = html.unescape(data['responseData']['translatedText']).strip()
        if not value or 'MYMEMORY WARNING' in value.upper() or 'QUERY LENGTH LIMIT' in value.upper():
            return None
        output.append(value)
    return ' '.join(output) or None

_LOCAL_LOCK = Lock()

@lru_cache(maxsize=1)
def _load_nllb():
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    name = 'facebook/nllb-200-distilled-600M'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(name, src_lang='hin_Deva')
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
    return torch, tokenizer, model, device


def _local_nllb(text):
    lang, _ = script_info(text)
    if not lang.startswith(('Hindi', 'Bengali')):
        return None
    with _LOCAL_LOCK:
        torch, tokenizer, model, device = _load_nllb()
        tokenizer.src_lang = 'ben_Beng' if lang.startswith('Bengali') else 'hin_Deva'
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            outputs = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids('eng_Latn'), max_new_tokens=256)
        return tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].strip() or None


def translate_text(text):
    """Return actual English text or None; never substitute a stance label."""
    text = text.strip()
    normalized = _key(text)
    if normalized in EXAMPLES:
        return EXAMPLES[normalized]
    cached = _dataset_cache().get(normalized)
    if cached:
        return cached
    return _translate_new(text)

# Cache successful requests only; failures remain retryable.
@lru_cache(maxsize=256)
def _successful_translation(text, mode, has_key):
    # has_key is deliberately not a secret; config changes require server restart.
    if mode == 'local':
        try:
            value = _local_nllb(text)
            if value:
                return value
        except Exception as e:
            LOG.warning('Local translation failed: %s', type(e).__name__)
        raise RuntimeError('Local translation unavailable')
    key = os.environ.get('GOOGLE_TRANSLATE_API_KEY', '').strip()
    if key:
        try:
            value = _google_cloud(text, key)
            if value:
                return value
        except Exception as e:
            LOG.warning('Cloud translation failed: %s', type(e).__name__)
    try:
        value = _mymemory(text)
        if value:
            return value
    except Exception as e:
        LOG.warning('MyMemory translation failed: %s', type(e).__name__)
    raise RuntimeError('Live translation unavailable')


def _translate_new(text):
    try:
        return _successful_translation(text, os.environ.get('TRANSLATION_MODE', 'web').lower(), bool(os.environ.get('GOOGLE_TRANSLATE_API_KEY')))
    except RuntimeError:
        return None
