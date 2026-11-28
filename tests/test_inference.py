import pytest
from src.inference import Predictor
@pytest.fixture(scope='module')
def predictor():return Predictor()
def test_hindi(predictor):
    result=predictor.predict('जलवायु परिवर्तन गंभीर है!',translate=False);assert result['stance'] in ['Against','Favour','None'];assert abs(sum(result['probabilities'].values())-1)<1e-7;assert 'top_words' in result

def test_empty(predictor):
    with pytest.raises(ValueError):predictor.predict('',translate=False)
def test_bengali(predictor):
    if predictor.preview:
        with pytest.raises(ValueError,match='Bengali prediction'):predictor.predict('জলবায়ু পরিবর্তন গুরুতর।',translate=False)
    else:assert predictor.predict('জলবায়ু পরিবর্তন গুরুতর।',translate=False)['language']=='Bengali'
def test_truncation(predictor):assert predictor.predict('जलवायु '*400,translate=False)['truncated']
