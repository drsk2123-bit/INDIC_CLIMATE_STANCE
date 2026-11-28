import argparse,time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion,Pipeline
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from src.common import context,metrics,save_result,prediction_rows,read,DATA
from src.preprocess import normalize
METHODS=['none','class_weight','smote']
def native_features():
    return FeatureUnion([('word',TfidfVectorizer(preprocessor=normalize,token_pattern=r'(?u)\S+',ngram_range=(1,2),max_features=25000)),('char',TfidfVectorizer(preprocessor=normalize,analyzer='char_wb',ngram_range=(2,5),max_features=45000))])
def pipeline(method,y):
    steps=[('features',native_features())]
    if method=='smote':
        k=min(5,int(pd.Series(y).value_counts().min())-1)
        if k<1: raise ValueError('SMOTE needs at least two samples per class in training fold')
        steps.append(('smote',SMOTE(random_state=42,k_neighbors=k)))
    steps.append(('classifier',LogisticRegression(max_iter=1000,class_weight='balanced' if method=='class_weight' else None,random_state=42)))
    return ImbPipeline(steps)
def run(preview=False,english=False):
    df,splits,out=context(preview); views={'native':df.text.to_numpy()}
    if english:
        path=(DATA/'preview' if preview else DATA)/'translations.csv'; trans=read(path).set_index('row_id').reindex(df.index)
        if trans.translation.isna().any() or trans.translation.fillna('').str.strip().eq('').any(): raise ValueError('Translation cache missing or empty; run offline NLLB translation first')
        translated=trans.translation.fillna('').to_numpy(); views={'english':translated,'native_english':np.array([a+' <english> '+b for a,b in zip(df.text,translated)])}
    for view,x in views.items():
        for method in (['none'] if english else METHODS):
            runs=[]; rows=[]; start=time.monotonic()
            for i,fold in enumerate(splits['folds']):
                tr,va=fold['train'],fold['validation']; clf=pipeline(method,df.label.iloc[tr]);clf.fit(x[tr],df.label.iloc[tr]);p=clf.predict_proba(x[va]); rows+=prediction_rows(df,va,p,clf.classes_,i);runs.append(metrics(df.label.iloc[va],clf.predict(x[va]),df.language.iloc[va]))
            save_result(out,f'{view}_{method}','Logistic Regression','TF-IDF '+view,method,'development 5-fold CV',runs,rows)
            print('Seconds:',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');p.add_argument('--english',action='store_true');a=p.parse_args();run(a.preview,a.english)
