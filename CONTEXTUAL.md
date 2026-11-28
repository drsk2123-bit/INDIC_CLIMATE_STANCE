# Contextual stance mode (optional demo enhancement)

This extension reads the complete statement, uses the fixed climate claim, and asks a multilingual language model to classify the stance and translate the input. Explicit standalone yes/no replies are interpreted relative to that claim; unrelated statements containing yes/no are not treated as standalone replies. The original university experiment, saved model scores and datasets are unchanged. The new contextual engine is **not** the previously trained mBERT model. Its weights were not included in the exported project.

## Local Windows setup (no API key)

Install Ollama from https://ollama.com/download/windows and ensure its service is running. From the project folder in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3:4b
$env:CONTEXTUAL_MODE = "ollama"
$env:OLLAMA_MODEL = "qwen3:4b"
.\.venv\Scripts\python.exe app.py
```

The model download and inference require several GB of disk and RAM; performance varies with hardware. Open http://127.0.0.1:8000. Look for `Contextual engine: ollama` and `Contextual decision (ollama: qwen3:4b)` on the output for a nontrivial statement. If inference fails, the site explicitly marks the lightweight fallback. The local contextual request stays on loopback; if external translation is consented to and contextual inference fails, the translation fallback may use an external service.

## Cloud mode for Render or local use

Create a Gemini API key in https://aistudio.google.com/apikey. Configure billing and limits as appropriate; model availability, quotas and charges depend on account/provider. Do not commit the key or paste it into chat. Set `CONTEXTUAL_MODE=gemini`, `GEMINI_API_KEY` to the secret value, and `GEMINI_MODEL=gemini-3.5-flash-lite` (or another available structured-output-capable model ID) in Render's Environment settings. Keep the existing build and start commands. Leave local NLLB and Ollama disabled on free Render. For local PowerShell, use environment variables in the same terminal that starts the server:

```powershell
$env:CONTEXTUAL_MODE = "gemini"
$env:GEMINI_API_KEY = "YOUR_KEY_HERE"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
.\.venv\Scripts\python.exe app.py
```

Only send text to the cloud if the website's consent box is checked. Keep any key private. A public service using an API key can consume quota or incur charges; restrict access or implement appropriate server-side rate limits before allowing unrestricted public use. The free Render instance does not run the remote model itself. With no mode or key, the lightweight demo runs as before; `auto` enables Gemini only if its key is configured.

## Verification

The integration unit tests validate direct yes/no handling, consent, request construction, response validation, and fallback behavior with mocked HTTP responses. They do **not** establish live contextual model accuracy. To check the configured engine on a small 30-case authored diagnostic, run in a second terminal with the same environment variables and dependencies:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_contextual
# For cloud mode only, explicitly permit requests:
.\.venv\Scripts\python.exe -m src.evaluate_contextual --allow-cloud
```

This saves actual outputs and metrics to `results/contextual_challenge_run.json`. No contextual performance numbers are bundled. The challenge includes negation pairs and unrelated yes/no inputs, and is not an independent or real-world benchmark. Inspect failed and ambiguous cases manually. The fixed-claim convention treats explicit rejection of climate action as Against; opposing a specific policy alone is not sufficient. A new model can still misunderstand negation, sarcasm, code-mixing and ambiguous opinions. There is no guarantee of perfect accuracy.

The UI labels the final decision method and explanation. Probability bars and contributing words are from the lightweight classifier, not the contextual engine. Do not describe them as contextual confidence. Report contextual mode as a separate demo enhancement, not a measured result of the original research models. Confirm with faculty whether external AI services are acceptable.


### Decision-priority correction
The contextual model can disagree with the scoped rules. For a narrow explicit final assertion, a conflicting contextual answer is overridden by the scoped rule; both decisions are recorded and the output is flagged for review. Complex, conditional, quoted and ambiguous examples do not receive this new override. The original classifier probabilities and word contributions are collapsed under diagnostic details for non-classifier decisions. The original research results and model weights are unchanged. Regression tests simulate wrong contextual answers, including both Favour and None for a Hinglish denial. 81 tests passed and the Flask module was skipped in the review environment; live Ollama, browser and translation behavior still require testing. This does not guarantee arbitrary-input accuracy.

### Explicit dismissal idioms
The live demo also recognizes narrowly scoped final assertions calling climate change an excuse, myth, hoax or rumour, including Hindi/Hinglish and Bengali variants, and paired explicit negations. The added regression tests simulate a wrong contextual answer and check that reported speech, questions and conditionals are not given decisive rule priority. This is a development fix, not a new independent accuracy result. Live model accuracy remains unverified; use `python -m src.evaluate_contextual` with the configured local model to assess a batch before further changes.
