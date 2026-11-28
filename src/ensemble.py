import numpy as np
from src.common import context,read,metrics,save_result,prediction_rows,LABELS

def run():
    df,splits,out=context(False);a=read(out/'finetuned_muril_predictions.csv');b=read(out/'finetuned_xlmr_predictions.csv');m=a.merge(b,on=['row_id','fold'],suffixes=('_a','_b'),validate='one_to_one');assert len(m)==len(a)==len(b), 'Use matching seeds and test rows';scores=[];rows=[]
    for seed,g in m.groupby('fold'):
        ids=g.row_id.tolist();assert set(ids)==set(splits['test']);p=(g[['p_'+k+'_a' for k in LABELS]].to_numpy()+g[['p_'+k+'_b' for k in LABELS]].to_numpy())/2;rows+=prediction_rows(df,ids,p,LABELS,int(seed));scores.append(metrics(df.label.iloc[ids],np.array(LABELS)[p.argmax(1)],df.language.iloc[ids]))
    save_result(out,'ensemble','MuRIL + XLM-R','mean probabilities','class_weight','held-out test (fixed validation selection)',scores,rows)
if __name__=='__main__':run()
