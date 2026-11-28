import csv,json
from pathlib import Path
from flask import Flask,request,jsonify,render_template,send_from_directory,abort
from src.inference import Predictor
from src import contextual
ROOT=Path(__file__).resolve().parent
app=Flask(__name__);app.config['MAX_CONTENT_LENGTH']=24*1024
predictor=Predictor()
OUT=ROOT/'results'/('preview' if predictor.preview else '')

def load_json(path):return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
def load_csv(path):
    if not path.exists():return []
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
@app.get('/')
def home():return render_template('index.html',preview=predictor.preview,ready=predictor.model is not None,model_name=predictor.model_name,context_mode=contextual.mode())
@app.post('/api/predict')
def api():
    payload=request.get_json(silent=True)
    if not isinstance(payload,dict):return jsonify(error='Send JSON with a text field.'),400
    try:return jsonify(predictor.predict(payload.get('text'), external_consent=payload.get('consent') is True))
    except ValueError as e:return jsonify(error=str(e)),400
    except RuntimeError as e:return jsonify(error=str(e)),503
@app.get('/healthz')
def health():return jsonify(status='ok',model_ready=predictor.model is not None,preview=predictor.preview,model_name=predictor.model_name,context_mode=contextual.mode()),200
@app.get('/results')
def results():
    rows=load_csv(OUT/'results.csv');eda=load_json(OUT/'eda/eda_summary.json');slices=load_csv(OUT/'slices.csv');meta=load_json(predictor.folder/'metadata.json'); translation=load_json(OUT/'translation_summary.json'); existing={r['experiment'] for r in rows};expected=['native_none','native_class_weight','native_smote','english_none','native_english_none']+[f'{m}_{a}_{h}' for m in ['muril','xlmr'] for a in ['lr','mlp'] for h in ['none','class_weight','smote','borderline_smote','smote_tomek']]+['finetuned_muril','finetuned_xlmr','finetuned_mbert','ensemble','heldout_final'];pending=[x for x in expected if x not in existing];images=[x for x in ['eda/class_distribution.png','eda/smote_distribution.png','confusion_matrix.png','embedding_comparison.png'] if (OUT/x).is_file()];return render_template('results.html',preview=predictor.preview,rows=rows,eda=eda,slices=slices,meta=meta,pending=pending,images=images,translation=translation,open_eval=load_json(ROOT/'results/open_text_evaluation.json'),model_name=predictor.model_name,fresh_eval=load_json(ROOT/'results/open_text_fresh_evaluation.json'))
@app.get('/figures/<path:name>')
def figure(name):
    allowed={'eda/class_distribution.png','eda/smote_distribution.png','confusion_matrix.png','embedding_comparison.png'}
    if name not in allowed:abort(404)
    return send_from_directory(OUT,name)
@app.get('/about')
def about():return render_template('about.html',preview=predictor.preview)
if __name__=='__main__':app.run(host='127.0.0.1',port=8000,debug=False)
