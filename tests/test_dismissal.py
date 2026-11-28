import pytest
from src import contextual
from src.inference import Predictor
from src.negation import scoped_stance, decisive_rule

@pytest.mark.parametrize('text,expected', [
 ('Garmi toh har saal padti hai, global warming bas bahana hai','Against'),
 ('Garmi toh har saal padti hai, global warming bas bahana nahi hai','Favour'),
 ('Global warming is just an excuse.','Against'),
 ('Global warming is not just an excuse.','Favour'),
 ('Climate change is a myth.','Against'),
 ('Climate change is not a myth.','Favour'),
 ('जलवायु परिवर्तन सिर्फ एक अफवाह है।','Against'),
 ('जलवायु परिवर्तन सिर्फ एक अफवाह नहीं है।','Favour'),
 ('জলবায়ু পরিবর্তন শুধু অজুহাত।','Against'),
 ('জলবায়ু পরিবর্তন শুধু অজুহাত নয়।','Favour'),
])
def test_dismissal(monkeypatch,text,expected):
    monkeypatch.setenv('STANCE_MODEL','open_text')
    monkeypatch.setenv('CONTEXTUAL_MODE','ollama')
    monkeypatch.setattr(contextual,'analyse',lambda *args:{'stance':'None','translation':'mock','reason':'mock','needs_review':True,'engine':'mock'})
    r=Predictor().predict(text,translate=False)
    assert r['stance']==expected
    assert r['decision_method']=='scoped_rule_conflict'

@pytest.mark.parametrize('text',[
 'Is global warming just an excuse?',
 'He says global warming is a hoax.',
 'If global warming is a myth.',
 'My teacher says climate change is just a myth.',
 'People who say global warming is a hoax are wrong.',
 'Climate policy is too expensive.',
 'Global warming is an excuse for skipping class.',
])
def test_no_decisive_override(text):
    assert not decisive_rule(text,scoped_stance(text))
