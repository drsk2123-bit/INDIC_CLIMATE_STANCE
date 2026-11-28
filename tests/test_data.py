import json
import numpy as np
import pytest
from src.common import DATA,read,LABELS,ROOT
from src.preprocess import normalize
from src.baselines import pipeline

def check(folder,counts):
    df=read(folder/'dataset.csv');s=json.loads((folder/'splits.json').read_text());assert df.language.value_counts().to_dict()==counts;assert set(df.label)==set(LABELS);assert df.text.map(normalize).is_unique;assert df.text.str.strip().ne('').all();tr,va,te=(set(s[x]) for x in ['train','validation','test']);assert not(tr&va or tr&te or va&te);assert tr|va|te==set(range(len(df)));all_val=[]
    for fold in s['folds']:
        a,b=set(fold['train']),set(fold['validation']);assert not(a&b or a&te or b&te);assert a|b==tr|va;all_val.extend(b)
    assert len(all_val)==len(set(all_val))==len(tr|va)
    return df,s

def test_hindi_preview():check(DATA/'preview',{'hi':500})
def test_full_bilingual_data():
    if not (DATA/'dataset.csv').exists():pytest.skip('Dhoroni download pending')
    check(DATA,{'hi':500,'bn':500})
def test_sampler_only_fits_train(monkeypatch):
    from imblearn.over_sampling import SMOTE
    df,s=check(DATA/'preview',{'hi':500});f=s['folds'][0];tr,va=f['train'],f['validation'];seen=[];original=SMOTE.fit_resample
    def spy(self,X,y,**params):seen.append((X.shape[0],len(y)));return original(self,X,y,**params)
    monkeypatch.setattr(SMOTE,'fit_resample',spy);m=pipeline('smote',df.label.iloc[tr]);m.fit(df.text.iloc[tr],df.label.iloc[tr]);pred=m.predict(df.text.iloc[va]);m.predict(df.text.iloc[s['test']]);assert seen==[(len(tr),len(tr))];assert len(pred)==len(va)
