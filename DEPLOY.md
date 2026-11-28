# Run and deploy

## 1. Local setup (Python 3.13.5)
Windows PowerShell (run from the extracted repository):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8000. The bundled final model is bilingual. Check `/healthz` for `preview: false` and `model_ready: true`. Test actual Hindi and Bengali predictions and live English translation; translation failure must be disclosed.

## 2. Render
1. Verify the bundled bilingual model under `models/final_model.joblib`, and rerun `python -m pytest -q` with Flask installed.
2. Create your own empty GitHub repository. This exported package has no .git directory. Initialise your own repository and commit your actual work honestly.
3. In your repository folder run `git init`, `git add .`, `git commit -m "Add trained bilingual project"`, `git branch -M main`, then `git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git`, then `git push -u origin main`. If you already have an origin, use `git remote set-url origin ...`.
4. In Render, New > Blueprint, connect your GitHub repository and select the included `render.yaml`. Or choose New > Web Service: Python runtime, Free plan, build `pip install -r requirements.txt`, start `gunicorn app:app --workers 1 --timeout 120`, health path `/healthz`. The web requirements deliberately omit torch/transformers and imbalanced-learn.
5. Deploy and open the assigned onrender.com URL. Check `/healthz`: status 200, model_ready true, preview false. Check `/`, `/results`, `/about`; try Hindi and Bengali predictions and translation fallback. The free service may sleep after idle time; open it before the demo. Check current Render limits in dashboard.
6. On the running machine, use `python -m src.check_memory` (requires psutil) to measure the model/process RSS, and observe the actual Render service memory logs. A model below 100 MB does not guarantee total memory below 512 MB.

No Render service or GitHub remote was created here. Do not claim a deployed URL until you have actually deployed it.

## Live translation configuration
See TRANSLATION.md. Keep TRANSLATION_MODE unset (or web) on the free instance. Optionally configure GOOGLE_TRANSLATE_API_KEY as a secret environment variable, never in Git.


## Open-text demo update

The website now defaults to a separate claim-aligned model trained on 297 AI-authored examples. The original 1,000-row experiment results and model are preserved; the original scores are not scores of this new model. See `GENERALIZATION.md` and `results/open_text_evaluation.json` for the separately measured 60-example synthetic development challenge, limitations and how to switch to the original model. Live translation and actual Render deployment still need verification.

## Optional contextual mode

For contextual cloud predictions on Render, see CONTEXTUAL.md. Configure the API key only in the dashboard Environment settings, select an available Gemini model, and check consent before testing. Do not deploy Ollama or NLLB on the free instance. Protect quota/cost before sharing a publicly accessible API-backed demo. Live deployment and live contextual requests have not been verified here.
