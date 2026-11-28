"""Reproduce additional synthetic challenge; do not fit or tune on it."""
import csv,json,joblib
from sklearn.metrics import f1_score,accuracy_score
from src.train_open_text import load,ROOT
from src.preprocess import normalize

def run():
    rows=load('fresh_eval'); assert not {normalize(r['text']) for r in rows}&{normalize(r['text']) for r in load('train')+load('eval')}
    x=[r['text'] for r in rows]; y=[r['label'] for r in rows]
    models={'original':joblib.load(ROOT/'models/final_model.joblib'),'open_text':joblib.load(ROOT/'models/open_text.joblib')}
    results={'scope':'Additional synthetic challenge authored after model was fixed; small and not independently collected.','test_rows':len(rows)}
    for k,m in models.items():
        p=m.predict(x); results[k]={'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro')}
        for r,pred in zip(rows,p):r[k+'_prediction']=pred
    (ROOT/'results/open_text_fresh_evaluation.json').write_text(json.dumps(results,indent=2))
    with (ROOT/'results/open_text_fresh_predictions.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(results)
if __name__=='__main__':run()
