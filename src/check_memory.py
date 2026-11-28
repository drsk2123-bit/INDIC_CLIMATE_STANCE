import json,time
from pathlib import Path
import psutil
from src.inference import Predictor
p=psutil.Process();before=p.memory_info().rss;t=time.monotonic();model=Predictor();elapsed=time.monotonic()-t
if model.model is not None:model.predict('जलवायु परिवर्तन गंभीर है',translate=False)
info={'measurement':'standalone predictor process, not gunicorn server','rss_before_bytes':before,'rss_after_bytes':p.memory_info().rss,'load_seconds':elapsed,'preview':model.preview};print(json.dumps(info,indent=2));out=Path('results')/('preview' if model.preview else '');(out/'resource_usage.json').write_text(json.dumps(info,indent=2))
