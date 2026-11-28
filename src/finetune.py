import argparse,random,time
import numpy as np
from src.common import ROOT,context,metrics,save_result,prediction_rows,LABELS
from src.preprocess import normalize
MODELS={'mbert':'bert-base-multilingual-cased','muril':'google/muril-base-cased','xlmr':'xlm-roberta-base'}

def run(name,seeds,fast=False):
    import torch
    from torch.utils.data import Dataset,DataLoader
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
    from sklearn.utils.class_weight import compute_class_weight
    df,splits,out=context(False); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device',device);tok=AutoTokenizer.from_pretrained(MODELS[name]); epochs=2 if fast else 4;batch=8 if fast else 16
    class TextSet(Dataset):
        def __init__(self,idx):self.ids=idx
        def __len__(self):return len(self.ids)
        def __getitem__(self,i):
            row=df.iloc[self.ids[i]];return normalize(row.text),LABELS.index(row.label)
    def collate(items):
        texts,labels=zip(*items);return tok(list(texts),padding=True,truncation=True,max_length=128,return_tensors='pt'),torch.tensor(labels)
    def loader(ids,shuffle=False):return DataLoader(TextSet(ids),batch_size=batch,shuffle=shuffle,collate_fn=collate)
    scores=[];preds=[]
    for seed in seeds:
        start=time.monotonic();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        model=AutoModelForSequenceClassification.from_pretrained(MODELS[name],num_labels=3,id2label=dict(enumerate(LABELS)),label2id={k:i for i,k in enumerate(LABELS)}).to(device)
        train=splits['train']; val=splits['validation'];test=splits['test'];tr=loader(train,True);va=loader(val);te=loader(test)
        weights=compute_class_weight('balanced',classes=np.array(LABELS),y=df.label.iloc[train]);criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device));opt=torch.optim.AdamW(model.parameters(),lr=2e-5);total=len(tr)*epochs;sched=get_linear_schedule_with_warmup(opt,int(total*.1),total);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
        def predict(dl):
            model.eval();p=[]
            with torch.inference_mode():
                for x,y in dl:
                    with torch.autocast(device_type=device.type,enabled=device.type=='cuda'): logits=model(**x.to(device)).logits
                    p.append(torch.softmax(logits.float(),dim=-1).cpu().numpy())
            return np.concatenate(p)
        best=-1; checkpoint=ROOT/'artifacts'/f'{name}_{seed}_best.pt'
        for epoch in range(epochs):
            model.train()
            for x,y in tr:
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):loss=criterion(model(**x.to(device)).logits,y.to(device))
                scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);scaler.step(opt);scaler.update();sched.step()
            p=predict(va);score=metrics(df.label.iloc[val],np.array(LABELS)[p.argmax(1)],df.language.iloc[val])['macro_f1'];print(name,seed,epoch+1,'validation F1',score,flush=True)
            if score>best:best=score;torch.save(model.state_dict(),checkpoint)
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True));p=predict(te);score=metrics(df.label.iloc[test],np.array(LABELS)[p.argmax(1)],df.language.iloc[test]);scores.append(score);preds+=prediction_rows(df,test,p,LABELS,seed);checkpoint.unlink();del model,opt,scaler;torch.cuda.empty_cache();print('Seconds',round(time.monotonic()-start,2))
    save_result(out,'finetuned_'+name,name,'fine-tuned transformer','class_weight','held-out test (fixed validation selection)',scores,preds)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=list(MODELS),required=True);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--fast',action='store_true');a=p.parse_args();run(a.model,a.seeds,a.fast)
