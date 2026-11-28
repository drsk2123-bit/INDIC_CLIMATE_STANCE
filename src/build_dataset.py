import argparse
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold
from src.common import ROOT,DATA,read,dump,COLS,LABELS
from src.preprocess import normalize

def build(preview=False):
    hi=read(ROOT/'data/raw/hindi.csv'); df=hi if preview else pd.concat([hi,read(ROOT/'data/raw/bengali_dhoroni_sample.csv')[COLS]],ignore_index=True)
    df=df[COLS].sample(frac=1,random_state=42).reset_index(drop=True)
    assert len(df)==(500 if preview else 1000) and df.language.value_counts().to_dict()==({'hi':500} if preview else {'hi':500,'bn':500})
    assert set(df.label)==set(LABELS) and df.text.str.strip().ne('').all() and df.text.map(normalize).is_unique
    strat=df.language+'_'+df.label; ids=df.index.to_numpy()
    dev,test=train_test_split(ids,test_size=.15,random_state=42,stratify=strat)
    train,val=train_test_split(dev,test_size=15/85,random_state=42,stratify=strat.iloc[dev])
    # CV is confined to development set (85%); test never used for model selection.
    folds=[{'train':dev[a].tolist(),'validation':dev[b].tolist()} for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(dev,strat.iloc[dev])]
    folder=DATA/'preview' if preview else DATA;folder.mkdir(parents=True,exist_ok=True)
    df.to_csv(folder/'dataset.csv',index=False)
    for name,idx in [('train',train),('validation',val),('test',test)]: df.iloc[idx].assign(row_id=idx).to_csv(folder/(name+'.csv'),index=False)
    dump(folder/'splits.json',{'train':train.tolist(),'validation':val.tolist(),'test':test.tolist(),'folds':folds})
    print(df.groupby(['language','label']).size())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');build(p.parse_args().preview)
