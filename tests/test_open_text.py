import csv,json
from pathlib import Path
import pytest
from src.inference import Predictor
ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.parametrize('text,expected', [('जलवायु संकट को रोकने के लिए हमें कदम उठाने होंगे।','Favour'),('আজ আমার জন্মদিন।','None'),('global warming is a hoax','Against')])
def test_new_text(monkeypatch,text,expected):
    monkeypatch.setenv('STANCE_MODEL','open_text')
    p=Predictor().predict(text,translate=False)
    assert p['model_name']=='open_text'
    assert p['stance']==expected
    assert abs(sum(p['probabilities'].values())-1)<1e-6
    assert isinstance(p['uncertain'],bool)
def test_original_option(monkeypatch):
    monkeypatch.setenv('STANCE_MODEL','original')
    assert Predictor().model_name=='original_research'
def test_challenge_separate():
    def texts(name):
        with (ROOT/'data/generalization'/f'{name}.csv').open(encoding='utf8') as f:return {r['text'] for r in csv.DictReader(f)}
    assert not texts('train') & texts('eval')
    assert len(texts('train'))==297 and len(texts('eval'))==60
