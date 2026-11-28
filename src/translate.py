import argparse,time,hashlib
from functools import lru_cache
@lru_cache(maxsize=256)
def translate_text(text,retries=2):
    try: from deep_translator import GoogleTranslator
    except ImportError: return None
    for n in range(retries):
        try:
            value=GoogleTranslator(source='auto',target='en').translate(text[:4500]);return value if value else None
        except Exception:
            if n+1<retries:time.sleep(2**n)
    return None

def run(preview=False):
    import pandas as pd
    from src.common import DATA,context,read,dump
    df,_,out=context(preview);folder=DATA/'preview' if preview else DATA;path=folder/'translations.csv';cache={}
    if path.exists(): cache={r.text_sha256:r.translation for r in read(path).itertuples() if r.translation}
    rows=[]
    for i,t in enumerate(df.text):
        key=hashlib.sha256(t.encode()).hexdigest();v=cache.get(key) or translate_text(t);rows.append({'row_id':i,'text_sha256':key,'translation':v or '', 'status':'ok' if v else 'failed'})
        if (i+1)%20==0: pd.DataFrame(rows).to_csv(path,index=False); print('Translations processed',i+1,flush=True)
    pd.DataFrame(rows).to_csv(path,index=False);dump(out/'translation_summary.json',{'total':len(rows),'failures':sum(r['status']=='failed' for r in rows)});
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');run(p.parse_args().preview)
