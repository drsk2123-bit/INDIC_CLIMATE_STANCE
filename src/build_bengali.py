import argparse, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import ROOT,read
MAPPING={'positive':'Favour','negative':'Against','neutral':'None','problematic':'None'}

def build(path=None):
    if path is None:
        try:
            from huggingface_hub import snapshot_download
            root=Path(snapshot_download(repo_id='ciol-research/Dhoroni',repo_type='dataset',revision='main',allow_patterns=['*.csv','README.md']))
            print('Downloaded files:',[str(x) for x in root.rglob('*') if x.is_file()])
            path=root/'dataset.csv'
        except Exception as exc: raise SystemExit('Dhoroni download failed. Download dataset.csv manually and rerun --csv PATH. '+str(exc))
    df=read(path); print('Columns:',list(df.columns))
    if not {'Title','Stance Detection'}.issubset(df.columns): raise ValueError('Unexpected Dhoroni schema; inspect columns before mapping.')
    df=df.rename(columns={'Title':'text','Stance Detection':'original_label'})
    print('Original stance counts:',df.original_label.value_counts().to_dict())
    df['label']=df.original_label.str.strip().str.lower().map(MAPPING)
    if df.label.isna().any(): raise ValueError('Unmapped labels: '+str(df.loc[df.label.isna(),'original_label'].unique()))
    df.text=df.text.map(lambda x:' '.join(unicodedata.normalize('NFC',x).split()))
    df=df[df.text!='']; conflicts=df.groupby('text').label.nunique(); df=df[~df.text.isin(conflicts[conflicts>1].index)].drop_duplicates('text')
    counts=df.label.value_counts(); assert len(df)>=500
    shares=counts*500/len(df); quotas=shares.astype(int)
    for k in (shares-quotas).sort_values(ascending=False).index[:500-int(quotas.sum())]: quotas[k]+=1
    sample=pd.concat([df[df.label==k].sample(int(n),random_state=42) for k,n in quotas.items()]).sample(frac=1,random_state=42)
    sample=sample.assign(language='bn',source='dhoroni',style='')
    cols=['text','label','language','source','style','original_label']
    if 'File' in sample: cols+=['File']
    sample[cols].to_csv(ROOT/'data/raw/bengali_dhoroni_sample.csv',index=False)
    print('Sample counts:',sample.label.value_counts().to_dict())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv');build(p.parse_args().csv)
