import argparse,re
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from src.common import context,dump,LABELS
from src.baselines import native_features
from src.preprocess import normalize

def latin_share(t):
    letters=[c for c in t if c.isalpha()];return sum(c.isascii() for c in letters)/max(1,len(letters))
def chart(df,title,path):
    ax=df.plot.bar(figsize=(8,4),rot=0,color=['#268b79','#c77c42','#6878a5'][:len(df.columns)]);ax.set_title(title);ax.set_ylabel('Rows');ax.figure.tight_layout();ax.figure.savefig(path,dpi=130);plt.close(ax.figure)
def run(preview=False):
    df,splits,out=context(preview); dest=out/'eda';dest.mkdir(exist_ok=True)
    dist=pd.crosstab(df.language,df.label).reindex(columns=LABELS,fill_value=0);chart(dist,'Class distribution by language',dest/'class_distribution.png')
    train=df.iloc[splits['train']];x=native_features().fit_transform(train.text);k=min(5,int(train.label.value_counts().min())-1);_,y=SMOTE(k_neighbors=k,random_state=42).fit_resample(x,train.label);balance=pd.DataFrame({'before':train.label.value_counts(),'after':pd.Series(y).value_counts()}).reindex(LABELS);chart(balance,'SMOTE: training split only',dest/'smote_distribution.png')
    info={};
    for lang,g in df.groupby('language'):
        ws=g.text.str.split().str.len();cs=g.text.str.len();latin=g.text.map(latin_share);info[lang]={'rows':len(g),'mean_words':float(ws.mean()),'mean_chars':float(cs.mean()),'vocabulary':len(set(' '.join(g.text.map(normalize)).split())),'mean_latin_letter_share':float(latin.mean()),'latin_share_over_20_percent':float((latin>.2).mean()),'mixed_native_and_latin_share':float(g.text.map(lambda t:bool(re.search('[a-zA-Z]',t) and re.search('[\u0900-\u09ff]',t))).mean()),'emoji_share':float(g.text.str.contains('[\U0001F300-\U0001FAFF]').mean()),'hashtag_share':float(g.text.str.contains('#').mean())}
        plt.figure(figsize=(7,3));plt.hist(ws,bins=15,color='#268b79');plt.xlabel('Words');plt.ylabel('Rows');plt.title('Text length: '+lang);plt.tight_layout();plt.savefig(dest/('length_'+lang+'.png'),dpi=130);plt.close()
    dump(dest/'eda_summary.json',{'scope':'Hindi-only preview' if preview else 'Bilingual','total':len(df),'language':df.language.value_counts().to_dict(),'source':df.source.value_counts().to_dict(),'style':df['style'].value_counts().to_dict(),'classes':df.label.value_counts().to_dict(),'language_classes':dist.to_dict(orient='index'),'smote_train_counts':balance.to_dict(),'duplicates':int(df.text.map(normalize).duplicated().sum()),'missing_text':int(df.text.str.strip().eq('').sum()),'by_language':info,'top_words':{k:Counter(' '.join(g.text.map(normalize)).split()).most_common(15) for k,g in df.groupby('label')}})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');run(p.parse_args().preview)
