import pytest
from src.inference import Predictor
from src.negation import scoped_stance

@pytest.mark.parametrize('text,expected',[
 ('yaar garmi badh rahi hai, climate action zaroori nahi hai','Against'),
 ('yaar garmi badh rahi hai, climate action zaroori hai','Favour'),
 ('Climate action is not necessary.','Against'),
 ('Climate action is necessary.','Favour'),
 ('Global warming is not real.','Against'),
 ('We must not ignore climate change.','Favour'),
 ('जलवायु परिवर्तन गंभीर नहीं है।','Against'),
 ('जलवायु परिवर्तन गंभीर है।','Favour'),
 ('জলবায়ু পরিবর্তন গুরুতর নয়।','Against'),
 ('জলবায়ু পরিবর্তন গুরুতর।','Favour'),
 ('Climate action is not only necessary but urgent.','Favour'),
])
def test_scoped_pairs(text,expected):
    result=Predictor().predict(text,translate=False)
    assert result['stance']==expected
    assert result['decision_method']=='scoped_rule'
    assert abs(sum(result['probabilities'].values())-1)<1e-6

@pytest.mark.parametrize('text',[
 'My class is not cancelled.', 'आज कॉलेज बंद नहीं है।',
 'Climate action is not necessary according to him.',
 'Is climate action not necessary?',
 'Climate action is necessary. Climate change is not serious.',
 'Climate action is not unnecessary.',
])
def test_no_override(text):
    assert scoped_stance(text) is None

def test_research_unchanged(monkeypatch):
    monkeypatch.setenv('STANCE_MODEL','original')
    result=Predictor().predict('climate action zaroori nahi hai',translate=False)
    assert result['decision_method']=='classifier'
    assert result['stance']==result['base_stance']
