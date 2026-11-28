import argparse,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
from src.common import context,read,metrics,LABELS,dump
from src.eda import latin_share

def run(preview=False):
    df,splits,out=context(preview);p=read(out/'heldout_final_predictions.csv');p['confidence']=p[['p_'+k for k in LABELS]].max(axis=1);err=p[p.label!=p.prediction].sort_values('confidence',ascending=False);err.head(20).to_csv(out/'errors.csv',index=False)
    cm=confusion_matrix(p.label,p.prediction,labels=LABELS);ConfusionMatrixDisplay(cm,display_labels=LABELS).plot(cmap='Greens');plt.title('Held-out test');plt.tight_layout();plt.savefig(out/'confusion_matrix.png',dpi=140);plt.close()
    neg=p.text.str.contains(r'\b(?:nahi|nahin|not|no|na)\b|नहीं|नही|मत |না\b|নয়',case=False,regex=True); words=p.text.str.split().str.len();mix=p.text.map(lambda t:0<latin_share(t)<1)
    masks={'negation':neg,'code_mixed':mix,'short_<=8_words':words<=8,'long_>8_words':words>8}
    for key in ['language','style']:
        for v in p[key].unique(): masks[key+':'+(v or 'unspecified')]=p[key]==v
    rows=[]
    for name,mask in masks.items():
        g=p[mask];rows.append({'slice':name,'n':len(g),'macro_f1':metrics(g.label,g.prediction,g.language)['macro_f1'] if len(g) else None,'reliability':'low (<15)' if len(g)<15 else 'descriptive'})
    pd.DataFrame(rows).to_csv(out/'slices.csv',index=False);pairs=err.groupby(['label','prediction']).size().sort_values(ascending=False);dump(out/'error_summary.json',{'test_rows':len(p),'errors':len(err),'pairs':[{'actual':a,'predicted':b,'n':int(n)} for (a,b),n in pairs.items()]})
    (out/'summary.md').write_text(f'# Held-out analysis\n\nScope: {"Hindi-only synthetic preview" if preview else "Bilingual"}. {len(err)} errors in {len(p)} rows.\n\n'+('\n'.join(f'- {a} → {b}: {n}' for (a,b),n in pairs.items()) or 'No errors observed.')+'\n\nSlice scores under 15 examples are unreliable. Synthetic template patterns may inflate results; Dhoroni labels concern environmental stance rather than exactly the fixed claim.\n',encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');run(p.parse_args().preview)
