import json
import pytest
from src import contextual
from src.inference import Predictor

@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv('CONTEXTUAL_MODE','off')
    monkeypatch.setenv('STANCE_MODEL','open_text')

@pytest.mark.parametrize('text,label', [('Yes','Favour'),('No','Against'),('हाँ।','Favour'),('नहीं','Against'),('হ্যাঁ','Favour'),('না','Against'),('haan','Favour'),('nahi','Against')])
def test_direct(text,label):
    r=Predictor().predict(text,translate=False)
    assert r['stance']==label and r['decision_method']=='direct_reply'

@pytest.mark.parametrize('text',['yes?','no class today','I said no to the tax','nahi yaar, climate change ko ignore mat karo'])
def test_direct_scope(text): assert contextual.direct_reply(text) is None

class Response:
    status_code=200
    def __init__(self, data): self.data=data
    def json(self): return self.data

def fake_answer():
    return {'stance':'Against','translation':'Climate action is not necessary.','reason':'The speaker rejects the need for climate action.','needs_review':False}

def test_local_request(monkeypatch):
    def post(url,**kwargs):
        assert url=='http://127.0.0.1:11434/api/chat'
        assert kwargs['json']['format']==contextual.SCHEMA
        assert json.loads(kwargs['json']['messages'][1]['content'])['statement']=='climate action zaroori nahi hai'
        return Response({'message':{'content':json.dumps(fake_answer())}})
    monkeypatch.setattr(contextual.requests,'post',post)
    monkeypatch.setenv('CONTEXTUAL_MODE','ollama')
    r=Predictor().predict('climate action zaroori nahi hai')
    assert r['stance']=='Against' and r['decision_method']=='contextual'
    assert r['translation']==fake_answer()['translation']
    assert abs(sum(r['probabilities'].values())-1)<1e-6
    assert 'baseline only' in r['note']

def test_cloud_consent(monkeypatch):
    monkeypatch.setenv('CONTEXTUAL_MODE','gemini')
    monkeypatch.setenv('GEMINI_API_KEY','fake-test-key')
    def fail(*a,**kw): pytest.fail('Cloud request without consent')
    monkeypatch.setattr(contextual.requests,'post',fail)
    r=Predictor().predict('The climate is changing')
    assert r['context_status']=='consent_required' and r['uncertain']

def test_cloud_request(monkeypatch):
    monkeypatch.setenv('CONTEXTUAL_MODE','gemini')
    monkeypatch.setenv('GEMINI_API_KEY','fake-test-key')
    def post(url,**kwargs):
        assert url.startswith('https://generativelanguage.googleapis.com/')
        assert 'fake-test-key' not in url
        assert kwargs['headers']['x-goog-api-key']=='fake-test-key'
        return Response({'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(fake_answer())}]}}]})
    monkeypatch.setattr(contextual.requests,'post',post)
    r=Predictor().predict('climate action zaroori nahi hai',external_consent=True)
    assert r['context_status']=='success' and r['stance']=='Against'

@pytest.mark.parametrize('raw',['oops','{}','{"stance":"Favour","translation":"x","reason":"x","needs_review":"false"}'])
def test_bad_response(raw):
    with pytest.raises(contextual.ContextError): contextual._validate(raw)

def test_fallback(monkeypatch):
    monkeypatch.setenv('CONTEXTUAL_MODE','ollama')
    def fail(*args): raise contextual.ContextError('offline')
    monkeypatch.setattr(contextual,'analyse',fail)
    r=Predictor().predict('climate action zaroori nahi hai',translate=False)
    assert r['context_status']=='unavailable' and r['uncertain'] and r['decision_method']!='contextual'

def test_original_not_overwritten(monkeypatch):
    monkeypatch.setenv('STANCE_MODEL','original')
    monkeypatch.setenv('CONTEXTUAL_MODE','ollama')
    def fail(*args): pytest.fail('Original research model must remain independent')
    monkeypatch.setattr(contextual,'analyse',fail)
    r=Predictor().predict('climate action zaroori nahi hai',translate=False)
    assert r['decision_method']=='classifier'


@pytest.mark.parametrize('text,expected,incorrect',[
 ('yaar garmi badh rahi hai, climate action zaroori nahi hai','Against','Favour'),
 ('yaar garmi badh rahi hai, climate action zaroori nahi hai','Against','None'),
 ('yaar garmi badh rahi hai, climate action zaroori hai','Favour','Against'),
 ('Climate change is not serious.','Against','Favour'),
 ('Climate action is necessary.','Favour','None'),
 ('जलवायु परिवर्तन गंभीर नहीं है।','Against','Favour'),
 ('জলবায়ু পরিবর্তন গুরুতর নয়।','Against','Favour'),
])
def test_conflicting_context_cannot_override_explicit_final_clause(monkeypatch,text,expected,incorrect):
    monkeypatch.setenv('CONTEXTUAL_MODE','ollama')
    monkeypatch.setattr(contextual,'analyse',lambda *a: dict(fake_answer(),stance=incorrect,engine='mock'))
    r=Predictor().predict(text,translate=False)
    assert r['stance']==expected
    assert r['context_stance']==incorrect
    assert r['decision_method']=='scoped_rule_conflict'
    assert r['uncertain'] is True
    assert abs(sum(r['probabilities'].values())-1)<1e-6

@pytest.mark.parametrize('text',[
 'I do not think climate action is necessary.',
 'If climate action is not necessary.',
 'Climate action is not necessary, or is it?',
 'Climate action is not necessary 😂',
 'Climate action is necessary. Climate change is not serious.',
 'Climate action is not necessary according to him.',
])
def test_context_keeps_priority_for_complex_cases(monkeypatch,text):
    monkeypatch.setenv('CONTEXTUAL_MODE','ollama')
    monkeypatch.setattr(contextual,'analyse',lambda *a: dict(fake_answer(),stance='None',engine='mock'))
    r=Predictor().predict(text,translate=False)
    assert r['decision_method']=='contextual' and r['stance']=='None'
