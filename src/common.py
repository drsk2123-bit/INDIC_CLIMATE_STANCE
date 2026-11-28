from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed'; RESULTS=ROOT/'results'; MODELS=ROOT/'models'
LABELS=['Against','Favour','None']
COLS=['text','label','language','source','style']

def read(path): return pd.read_csv(path,keep_default_na=False)
def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def context(preview=False):
    folder=DATA/'preview' if preview else DATA
    out=RESULTS/'preview' if preview else RESULTS
    out.mkdir(parents=True,exist_ok=True)
    df=read(folder/'dataset.csv'); splits=json.loads((folder/'splits.json').read_text()); return df,splits,out

def metrics(y,p,langs):
    y,p,langs=map(np.asarray,(y,p,langs))
    r={'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'accuracy':accuracy_score(y,p)}
    for k,v in zip(LABELS,f1_score(y,p,labels=LABELS,average=None,zero_division=0)): r['f1_'+k]=v
    for l in ['hi','bn']:
        mask=langs==l; r['macro_f1_'+l]=f1_score(y[mask],p[mask],labels=LABELS,average='macro',zero_division=0) if mask.any() else None
    return r

def save_result(out,experiment,model,features,handling,protocol,runs,predictions):
    # All values originate in actual predictions; missing language scores stay empty.
    scores=pd.DataFrame(runs); row={'experiment':experiment,'model':model,'features':features,'imbalance_handling':handling,'protocol':protocol,'macro_f1_mean':scores.macro_f1.mean(),'macro_f1_std':scores.macro_f1.std(ddof=0),'n_folds_or_seeds':len(runs)}
    for k in ['accuracy','f1_Against','f1_Favour','f1_None','macro_f1_hi','macro_f1_bn']:
        row[k]=pd.to_numeric(scores[k],errors='coerce').mean()
    path=out/'results.csv'; old=read(path) if path.exists() else pd.DataFrame()
    if len(old): old=old[old.experiment!=experiment]
    pd.concat([old,pd.DataFrame([row])],ignore_index=True).to_csv(path,index=False)
    pred=pd.DataFrame(predictions); pred.to_csv(out/(experiment+'_predictions.csv'),index=False)
    dump(out/(experiment+'_confusion.json'),{'labels':LABELS,'matrix':confusion_matrix(pred.label,pred.prediction,labels=LABELS).tolist()})
    print(experiment,round(row['macro_f1_mean'],4),flush=True)
    return row

def prediction_rows(df,idx,probs,classes,fold):
    order=[list(classes).index(k) for k in LABELS]; probs=np.asarray(probs)[:,order]
    return [dict(row_id=int(i),fold=fold,text=df.iloc[i].text,label=df.iloc[i].label,language=df.iloc[i].language,style=df.iloc[i]['style'],prediction=LABELS[int(np.argmax(p))],**{'p_'+k:float(v) for k,v in zip(LABELS,p)}) for i,p in zip(idx,probs)]
