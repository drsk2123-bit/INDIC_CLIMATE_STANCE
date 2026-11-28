import json, os
from pathlib import Path
import joblib,numpy as np
from src.preprocess import normalize,script_info
from src.live_translate import translate_text
from src.negation import scoped_stance, decisive_rule
from src import contextual
ROOT=Path(__file__).resolve().parents[1]
class Predictor:
    def __init__(self):
        root=ROOT/'models'; self.preview=not (root/'final_model.joblib').exists(); self.folder=root/'preview' if self.preview else root
        self.model_name='original_research'
        path=self.folder/'final_model.joblib'
        if not self.preview and os.environ.get('STANCE_MODEL','open_text')=='open_text' and (root/'open_text.joblib').exists():
            path=root/'open_text.joblib'; self.model_name='open_text'
        self.model=joblib.load(path) if path.exists() else None
    def predict(self,text,translate=True,external_consent=False, use_context=True):
        if not isinstance(text,str) or not text.strip():raise ValueError('Enter non-empty text.')
        if self.model is None:raise RuntimeError('Model unavailable; run the training commands in README.')
        truncated=len(text)>2000;text=text[:2000]; language,script=script_info(text); cleaned=normalize(text)
        if not cleaned:raise ValueError('Enter non-empty text.')
        # A Hindi-only model should not claim Bengali competence.
        if self.preview and language.startswith('Bengali'):
            raise ValueError('Bengali prediction is disabled in the Hindi-only preview. Train the full model first.')
        p=self.model.predict_proba([cleaned])[0];i=int(p.argmax());label=str(self.model.classes_[i]);features=self.model.named_steps['features'];classifier=self.model.named_steps['classifier'];vec=features.transform([cleaned]).tocsr(); names=features.get_feature_names_out(); contributions=vec.data*classifier.coef_[i,vec.indices]; top=np.argsort(contributions)[::-1];explanation=[]
        for j in top:
            name=names[vec.indices[j]]
            if name.startswith('word__') and contributions[j]>0: explanation.append({'word':name.split('__',1)[1],'weight':float(contributions[j])})
            if len(explanation)==5:break
        raw_label=label
        rule=scoped_stance(cleaned) if self.model_name=='open_text' else None
        if rule:
            label=rule['stance']
        uncertain=bool(p[i]<0.55 or (np.sort(p)[-1]-np.sort(p)[-2])<0.20 or (rule and raw_label!=label))
        note=('Review recommended: the base model is uncertain or disagrees with the rule. ' if uncertain else '')
        note+=('Scoped language rule: '+rule['reason']+'. Matched: '+rule['evidence']+'. Base model predicted '+raw_label+'. The bars and contributing words describe the base model, not the rule-adjusted result. ' if rule else '')
        note+=('Open-text demo model. ' if self.model_name=='open_text' else 'Original research model. ')
        note+='Probabilities are uncalibrated, not accuracy estimates. English translation availability and quality vary.'
        result={'stance':label,'base_stance':raw_label,'decision_method':'scoped_rule' if rule else 'classifier','rule':rule,'probabilities':{str(k):float(v) for k,v in zip(self.model.classes_,p)},'language':language,'script':script,'translation':None,'truncated':truncated,'preview':self.preview,'top_words':explanation,'model_name':self.model_name,'uncertain':uncertain,'note':note}

        backend=contextual.mode() if use_context and self.model_name=='open_text' else 'off'
        result['context_status']='disabled'
        direct=contextual.direct_reply(text) if self.model_name=='open_text' else None
        if direct:
            result.update(stance=direct[0], translation=direct[1] if translate else None,
                          decision_method='direct_reply', rule={'stance':direct[0], 'reason':'Standalone answer to the displayed claim', 'evidence':text.strip()},
                          uncertain=truncated, note='Standalone yes/no reply interpreted against the fixed claim. Probability bars and words describe the base classifier only.')
            return result
        if backend!='off':
            if backend=='gemini' and not external_consent:
                result['context_status']='consent_required'
            else:
                try:
                    answer=contextual.analyse(text,backend)
                    result.update(stance=answer['stance'],translation=answer['translation'] if translate else None,
                                  decision_method='contextual',rule=None,context_status='success',context_engine=answer['engine'],
                                  context_reason=answer['reason'],uncertain=bool(answer['needs_review'] or truncated),
                                  note='Contextual model decision. The probability bars and word contributions are from the lightweight baseline only, not this contextual model. Contextual predictions and translations may be wrong.' )
                    result['context_stance']=answer['stance']
                    if rule and answer['stance'] != rule['stance'] and decisive_rule(cleaned,rule):
                        result.update(stance=rule['stance'],decision_method='scoped_rule_conflict',rule=rule,
                                      uncertain=True,note='Review recommended. Explicit final-clause rule takes priority over a conflicting contextual answer. The base classifier scores are diagnostic only; neither engine supplies a calibrated confidence for the final verdict.')
                    elif result['uncertain']:
                        result['note']='Review recommended. '+result['note']
                    return result
                except contextual.ContextError as exc:
                    result['context_status']='unavailable'
                    result['context_error']=str(exc)
            result['uncertain']=True
            result['note']='Contextual analysis unavailable; showing lightweight fallback only. '+result['note']
        if translate and external_consent:
            result['translation']=translate_text(text)
        return result
