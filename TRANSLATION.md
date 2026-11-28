# Website translation repair

The previous live translation used an unofficial Google endpoint via deep-translator. It could be rate-limited independently of the offline NLLB dataset translation. No classification model or evaluation results have changed.

## Default: lightweight, no API key required

Run `python app.py` using the web dependencies in requirements.txt. Exact dataset inputs use the saved 1,000 NLLB outputs; four built-in examples have manually verified translations. Other inputs use the public MyMemory API with a heuristic source language, subject to its quota, network availability, and translation quality. Long inputs are split into UTF-8-safe chunks. The anonymous service has a daily 5,000-character limit and a 500-byte request limit; see https://mymemory.translated.net/doc/usagelimits.php and https://mymemory.translated.net/doc/spec.php. Ambiguous Roman text may be unsupported. No private text should be sent. If providers fail, the website returns the stance but reports translation unavailable rather than inventing an output.

## Optional: local NLLB for the laptop (no per-request external service)

In Windows PowerShell, stop the existing Flask server with Ctrl+C. From the project folder, in the Python 3.13 virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-local-translation.txt
$env:TRANSLATION_MODE = "local"
.\.venv\Scripts\python.exe app.py
```

The first uncached native-script input downloads the NLLB-200 distilled 600M model. Allow several GB of RAM and disk space; CPU inference may be slow. The model is for noncommercial research (CC-BY-NC-4.0). NLLB expects native scripts; Roman and mixed-script translations can be poor. It truncates long source input at 512 tokens and caps output at 256 new tokens. Cache hits do not download the model. No training is needed. If Torchvision is already installed and causes an import error, remove it in the project venv. This local mode is not suitable for the free Render memory limit. Unset the variable to return to web mode (`Remove-Item Env:TRANSLATION_MODE`).

## Optional: official Google Cloud Translation for Render or local

Enable Cloud Translation API in a Google Cloud project, configure billing and create an API key restricted to the Cloud Translation API. Set GOOGLE_TRANSLATE_API_KEY as a secret environment variable in Render. Keep TRANSLATION_MODE unset or web. On cache misses the server first calls the official Basic v2 REST endpoint, then falls back to MyMemory if necessary. Google Cloud may charge for usage; restrict the key and monitor quotas and billing. Never put your key in source code, client JS or Git. See https://docs.cloud.google.com/translate/docs/setup and https://docs.cloud.google.com/translate/docs/reference/rest/v2/translate.

## Verification

The included tests exercise exact examples, dataset cache, mocked new-input providers, retry behavior and chunk limits. Test a novel Hindi and a novel Bengali sentence on your running server; test live translation separately from the demonstration buttons. Provider availability and full local NLLB inference were not verified in the packaging environment.
