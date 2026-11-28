"""Run an explicitly opted-in challenge against the configured contextual engine.
This is a small authored diagnostic, NOT an independent benchmark.
"""
import argparse
import csv
import json
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from src.inference import Predictor
from src import contextual

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allow-cloud', action='store_true', help='Allow sending these synthetic challenge texts to the cloud API; requests may cost money.')
    args = p.parse_args()
    backend = contextual.mode()
    if backend == 'off': p.error('Configure CONTEXTUAL_MODE=ollama or gemini first.')
    if backend == 'gemini' and not args.allow_cloud: p.error('Cloud requests require --allow-cloud.')
    predictor = Predictor()
    if predictor.model_name != 'open_text': p.error('Use STANCE_MODEL=open_text.')
    with (ROOT/'data/generalization/contextual_challenge.csv').open(encoding='utf-8', newline='') as f:
        cases = list(csv.DictReader(f))
    records = []
    for case in cases:
        r = predictor.predict(case['text'], translate=False, external_consent=args.allow_cloud)
        usable = r['decision_method'] in ('contextual','direct_reply')
        records.append({**case, 'prediction':r['stance'], 'method':r['decision_method'], 'context_status':r['context_status'], 'contextual_or_direct':usable, 'correct':r['stance']==case['expected']})
        print(case['id'], r['stance'], case['expected'], r['decision_method'], flush=True)
    good = [r for r in records if r['contextual_or_direct']]
    def score(rows):
        if not rows: return None
        y = [r['expected'] for r in rows]; pred = [r['prediction'] for r in rows]
        return {'n':len(rows),'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=['Favour','Against','None'],average='macro',zero_division=0)}
    summary = {'backend':backend,'model':contextual.model_name(backend),'authored_diagnostic':True,'total':len(records),'contextual_or_direct_count':len(good),'rule_conflict_count':sum(r['method']=='scoped_rule_conflict' for r in records),'fallback_count':sum(r['method'] not in ('contextual','direct_reply','scoped_rule_conflict') for r in records),'all_website_decisions':score(records),'contextual_or_direct_subset':score(good),'contextual_only':score([r for r in records if r['method']=='contextual'])}
    out = ROOT/'results/contextual_challenge_run.json'
    out.write_text(json.dumps({'summary':summary,'cases':records},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Saved',out)

if __name__=='__main__': main()
