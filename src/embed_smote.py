import argparse, hashlib, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE,BorderlineSMOTE
from imblearn.combine import SMOTETomek
from src.common import ROOT,context,metrics,save_result,prediction_rows,dump
from src.preprocess import normalize
MODELS={'muril':'google/muril-base-cased','xlmr':'xlm-roberta-base'}

def embeddings(df,name,fast=False):
    import torch
    from transformers import AutoTokenizer,AutoModel
    model_id=MODELS[name]; folder=ROOT/'artifacts';folder.mkdir(exist_ok=True)
    path=folder/('embeddings_'+name+'.npy');key=hashlib.sha256(('\n'.join(df.text)+model_id+'|128|mean').encode()).hexdigest();keyfile=path.with_suffix('.sha256')
    if path.exists() and keyfile.exists() and keyfile.read_text()==key:return np.load(path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');tok=AutoTokenizer.from_pretrained(model_id);model=AutoModel.from_pretrained(model_id).to(device).eval(); out=[];batch=8 if fast else 16
    with torch.inference_mode():
        for i in range(0,len(df),batch):
            t=tok([normalize(s) for s in df.text.iloc[i:i+batch]],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device);h=model(**t).last_hidden_state;m=t.attention_mask.unsqueeze(-1);out.append(((h*m).sum(1)/m.sum(1).clamp(min=1)).cpu().numpy())
    x=np.concatenate(out);np.save(path,x);keyfile.write_text(key);return x

def run(names,fast=False):
    df,splits,out=context(False)
    for name in names:
        x=embeddings(df,name,fast)
        for alg in ['lr','mlp']:
            for method in ['none','class_weight','smote','borderline_smote','smote_tomek']:
                start=time.monotonic();runs=[];rows=[]
                for i,f in enumerate(splits['folds']):
                    tr,va=f['train'],f['validation']; y=df.label.iloc[tr]; k=min(5,int(y.value_counts().min())-1);steps=[('scale',StandardScaler())]
                    if method=='smote':steps.append(('sample',SMOTE(k_neighbors=k,random_state=42)))
                    if method=='borderline_smote':steps.append(('sample',BorderlineSMOTE(k_neighbors=k,m_neighbors=min(10,len(y)-1),random_state=42)))
                    if method=='smote_tomek':steps.append(('sample',SMOTETomek(smote=SMOTE(k_neighbors=k,random_state=42),random_state=42)))
                    if alg=='lr': clf=LogisticRegression(max_iter=1500,random_state=42,class_weight='balanced' if method=='class_weight' else None)
                    else: clf=MLPClassifier(hidden_layer_sizes=(64,),max_iter=100 if fast else 250,random_state=42,alpha=.01)
                    steps.append(('classifier',clf));pipe=Pipeline(steps); kwargs={'classifier__sample_weight':compute_sample_weight('balanced',y)} if alg=='mlp' and method=='class_weight' else {};pipe.fit(x[tr],y,**kwargs);p=pipe.predict_proba(x[va]); rows+=prediction_rows(df,va,p,pipe.classes_,i);runs.append(metrics(df.label.iloc[va],pipe.predict(x[va]),df.language.iloc[va]))
                save_result(out,f'{name}_{alg}_{method}',alg.upper(),name+' embeddings',method,'development 5-fold CV',runs,rows);print('Seconds:',round(time.monotonic()-start,2),flush=True)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from src.common import read
    r=read(out/'results.csv');r=r[r.features.str.contains('embeddings')];ax=r.pivot_table(index=['features','model'],columns='imbalance_handling',values='macro_f1_mean').plot.bar(figsize=(12,5),ylim=(0,1),rot=15);ax.set_ylabel('CV Macro F1');ax.figure.tight_layout();ax.figure.savefig(out/'embedding_comparison.png',dpi=150);plt.close(ax.figure)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS));p.add_argument('--fast',action='store_true');a=p.parse_args();run(a.models,a.fast)
