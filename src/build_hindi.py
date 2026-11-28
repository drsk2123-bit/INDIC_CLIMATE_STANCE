import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from src.common import ROOT,read,COLS
from src.preprocess import normalize

def build():
    df=read(ROOT/'data/raw/hindi_extra.csv'); df['language']='hi';df['source']='synthetic-llm';df.text=df.text.map(lambda x:' '.join(x.split()))
    assert len(df)==500 and set(df.label)=={'Favour','Against','None'}
    norm=df.text.map(normalize); assert norm.is_unique
    x=TfidfVectorizer(analyzer='char',ngram_range=(3,5)).fit_transform(norm)
    sim=(x@x.T).toarray();import numpy as np;np.fill_diagonal(sim,0)
    if sim.max()>=.85: raise ValueError('Near duplicate (cosine >= .85) detected')
    df[COLS].to_csv(ROOT/'data/raw/hindi.csv',index=False);print('Hindi:',df.label.value_counts().to_dict(),'max similarity',round(float(sim.max()),4))
if __name__=='__main__':build()
