import pytest
from src.preprocess import normalize,script_info
@pytest.mark.parametrize('original,expected',[
 ('  hello    world ','hello world'),('ABC हिंदी','abc हिंदी'),('https://example.com hi','<url> hi'),('@user climate','<user> climate'),('#ClimateAction','climateaction'),('soooo hot!!!','soo hot!!'),('नहीं! क्या?','नहीं! क्या?'),('cafe\u0301','café'),('গরম খুব','গরম খুব'),('hot 😂','hot 😂')])
def test_normalize(original,expected):assert normalize(original)==expected
def test_emoji():assert normalize('hot 😂','token')=='hot <emoji>'
def test_script():assert script_info('বাংলা')[0]=='Bengali' and script_info('हिंदी climate')[1]=='Devanagari + Latin'
