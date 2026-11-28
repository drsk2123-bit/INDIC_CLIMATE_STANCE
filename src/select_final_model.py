import argparse,joblib,json
from sklearn.pipeline import Pipeline
from src.common import context,metrics,save_result,prediction_rows,read,MODELS,dump
from src.baselines import pipeline
def run(preview=False):
    df,splits,out=context(preview);results=read(out/'results.csv'); candidates=results[results.experiment.isin(['native_none', 'native_class_weight', 'native_smote']) & results.imbalance_handling.isin(['none','class_weight','smote']) & (results.protocol=='development 5-fold CV')];assert len(candidates)==3
    best=candidates.sort_values(['macro_f1_mean','experiment'],ascending=[False,True]).iloc[0]; method=best.imbalance_handling
    train=splits['train']+splits['validation'];test=splits['test']; x=df.text.to_numpy(); clf=pipeline(method,df.label.iloc[train]); clf.fit(x[train],df.label.iloc[train]);
    model=Pipeline([('features',clf.named_steps['features']),('classifier',clf.named_steps['classifier'])]); folder=MODELS/'preview' if preview else MODELS;folder.mkdir(exist_ok=True)
    target=folder/'final_model.joblib';joblib.dump(model,target,compress=3);assert target.stat().st_size<100*1024*1024
    probs=model.predict_proba(x[test]); pred=prediction_rows(df,test,probs,model.classes_,'test');score=metrics(df.label.iloc[test],model.predict(x[test]),df.language.iloc[test]);save_result(out,'heldout_final','Logistic Regression','TF-IDF native',method,'held-out test',[score],pred)
    dump(folder/'label_map.json',{str(i):str(k) for i,k in enumerate(model.classes_)})
    dump(folder/'metadata.json',{'preview':preview,'selection':best.experiment,'cv_macro_f1':float(best.macro_f1_mean),'model_bytes':target.stat().st_size,'train_rows':len(train),'test_rows':len(test),'test_metrics':score})
    (folder/'model_card.md').write_text(f'# Model card\n\nScope: {"Hindi-only synthetic preview; not valid bilingual evaluation" if preview else "Hindi synthetic + Bengali Dhoroni"}.\n\nSelected by development CV: {best.experiment}.\n\nHeld-out metrics: see metadata.json.\n\nLimitations: synthetic template patterns, news headline label/claim mismatch, domain shift, Roman Bengali underrepresentation, uncalibrated probabilities.\n',encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');run(p.parse_args().preview)
