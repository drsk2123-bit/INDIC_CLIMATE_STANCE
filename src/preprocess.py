import re, unicodedata

def normalize(text, emoji='keep'):
    text=unicodedata.normalize('NFC',str(text))
    text=re.sub(r'https?://\S+|www\.\S+',' <url> ',text,flags=re.I)
    text=re.sub(r'(?<!\w)@\w+',' <user> ',text)
    text=re.sub(r'#(?=\w)','',text)
    text=re.sub(r'[A-Z]+',lambda m:m.group().lower(),text)
    text=re.sub(r'([a-zA-Z!?])\1{2,}',r'\1\1',text)
    if emoji=='token':
        text=re.sub(r'[\U0001F300-\U0001FAFF\u2600-\u27BF]',' <emoji> ',text)
    return ' '.join(text.split())

def script_info(text):
    hi=sum('\u0900'<=c<='\u097f' for c in text)
    bn=sum('\u0980'<=c<='\u09ff' for c in text)
    latin=sum(c.isascii() and c.isalpha() for c in text)
    if hi or bn:
        lang='Hindi' if hi>=bn else 'Bengali'
        script='Devanagari' if hi>=bn else 'Bengali'
        return lang,script+(' + Latin' if latin else '')
    words=set(re.findall(r'[a-z]+',text.lower()))
    b=len(words & {'ami','amra','ache','hobe','kintu','jonno','bangla','kore','khub','na','eta','gorom'})
    h=len(words & {'hai','hain','nahi','nahin','kya','karna','bahut','yaar','aur','ka','ki','ko','garmi'})
    return ('Bengali (heuristic)' if b>h else 'Hindi (heuristic)' if h>b else 'Undetermined (Roman text)'), 'Latin / other'
