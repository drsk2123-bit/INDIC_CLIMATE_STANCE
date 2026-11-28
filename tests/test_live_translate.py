from src import live_translate as t


def test_demo_negation():
    assert t.translate_text('जलवायु परिवर्तन को नज़रअंदाज़ नहीं कर सकते।') == 'We cannot ignore climate change.'


def test_dataset_cache():
    cache = t._dataset_cache()
    assert len(cache) == 1000
    source, translated = next(iter(cache.items()))
    assert t.translate_text(source) == translated


def test_new_text_mymemory(monkeypatch):
    monkeypatch.delenv('GOOGLE_TRANSLATE_API_KEY', raising=False)
    monkeypatch.setenv('TRANSLATION_MODE', 'web')
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'responseStatus':200, 'responseData':{'translatedText':'A new sentence.'}}
    def get(url, params, timeout):
        assert params['langpair'] == 'bn|en'
        return Response()
    monkeypatch.setattr(t.requests, 'get', get)
    assert t.translate_text('আজ নতুন বাক্য।') == 'A new sentence.'


def test_failed_translation_is_retryable(monkeypatch):
    monkeypatch.delenv('GOOGLE_TRANSLATE_API_KEY', raising=False)
    monkeypatch.setenv('TRANSLATION_MODE', 'web')
    text = 'यह एक अलग परीक्षण है।'
    monkeypatch.setattr(t, '_mymemory', lambda text: None)
    assert t.translate_text(text) is None
    monkeypatch.setattr(t, '_mymemory', lambda text: 'A separate test.')
    assert t.translate_text(text) == 'A separate test.'


def test_chunk_size():
    chunks = list(t._chunks('जलवायु ' * 300))
    assert all(len(c.encode()) <= 480 for c in chunks)
    assert ' '.join(chunks) == ('जलवायु ' * 300).strip()


def test_local_mode(monkeypatch):
    monkeypatch.setenv('TRANSLATION_MODE', 'local')
    monkeypatch.setattr(t, '_local_nllb', lambda text: 'Local translation.')
    assert t.translate_text('यह स्थानीय उदाहरण है।') == 'Local translation.'
