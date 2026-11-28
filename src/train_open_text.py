"""Separate claim-aligned demo model; does not overwrite original experiments."""
import csv,json
from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score
from src.preprocess import normalize
ROOT=Path(__file__).resolve().parents[1]
LABELS=['Against','Favour','None']

def load(name):
    with (ROOT/'data/generalization'/f'{name}.csv').open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def run():
    train,test=load('train'),load('eval')
    assert len({normalize(r['text']) for r in train+test})==len(train)+len(test)
    features=FeatureUnion([('word',TfidfVectorizer(preprocessor=normalize,token_pattern=r'(?u)\S+',ngram_range=(1,2))),('char',TfidfVectorizer(preprocessor=normalize,analyzer='char_wb',ngram_range=(2,5)))])
    clf=Pipeline([('features',features),('classifier',LogisticRegression(C=4,max_iter=1000,class_weight='balanced',random_state=42))])
    clf.fit([r['text'] for r in train],[r['label'] for r in train])
    joblib.dump(clf,ROOT/'models/open_text.joblib',compress=3)
    old=joblib.load(ROOT/'models/final_model.joblib')
    x=[r['text'] for r in test]; y=[r['label'] for r in test]
    p0=old.predict(x); p1=clf.predict(x)
    def score(indices,p):
        a=[y[i] for i in indices]; b=[p[i] for i in indices]
        return {'n':len(a),'accuracy':accuracy_score(a,b),'macro_f1':f1_score(a,b,labels=LABELS,average='macro',zero_division=0)}
    results={'scope':'Separate synthetic development challenge; inspected during demo model revision. Not a real-world benchmark or original project test set.','train_rows':len(train),'test_rows':len(test),'original':{},'open_text':{}}
    for name,p in [('original',p0),('open_text',p1)]:
        for lang in ['all','hi','bn','roman_hi','roman_bn','en']:
            ix=[i for i,r in enumerate(test) if lang=='all' or r['language']==lang]
            results[name][lang]=score(ix,p)
    with (ROOT/'results/open_text_predictions.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(test[0])+['original_prediction','open_text_prediction']);w.writeheader();w.writerows(dict(r,original_prediction=a,open_text_prediction=b) for r,a,b in zip(test,p0,p1))
    (ROOT/'results/open_text_evaluation.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps(results,indent=2))
if __name__=='__main__':run()
