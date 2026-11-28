import pytest
pytest.importorskip('flask',reason='Flask not installed in this execution environment')
from app import app,predictor
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr('src.inference.translate_text',lambda text:None)
    return app.test_client()
def test_pages(client):
    for path in ['/','/results','/about','/healthz']:assert client.get(path).status_code==200
    assert client.get('/healthz').json['model_ready']
def test_hindi(client):
    r=client.post('/api/predict',json={'text':'जलवायु परिवर्तन गंभीर है'});assert r.status_code==200;assert abs(sum(r.json['probabilities'].values())-1)<1e-6

def test_bengali(client):
    r=client.post('/api/predict',json={'text':'জলবায়ু পরিবর্তন গুরুতর।'});assert r.status_code==(400 if predictor.preview else 200)
def test_empty(client):assert client.post('/api/predict',json={'text':' '}).status_code==400
def test_invalid(client):assert client.post('/api/predict',json=['bad']).status_code==400
