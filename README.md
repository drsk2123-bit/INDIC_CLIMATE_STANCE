# Indic Climate Stance Challenge

A university NLP research project classifying stance toward **Climate change and global warming is a serious concern** in Hindi and Bengali. Solo project configuration. Favour, Against, None are the three stance labels. Main metric: Macro F1.

## Current delivery status
The completed bilingual archive contains 1,000 rows, 1,000 nonempty NLLB translations, 30 recorded experiments, and a trained lightweight model. The saved metrics are verified against the exported predictions. Hindi-only preview files are historical, not final results. Colab training and the reported 24 passing tests were completed by the student; local/live translation and public deployment still need verification. The final model has substantially weaker Bengali than Hindi performance. Do not claim that nonempty translations prove accurate translation.

## Quick start
Python 3.13.5 locally, from repository root:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8000. The bundled final model accepts Hindi and Bengali; Roman-script detection is heuristic. Results page distinguishes pending experiments. `/healthz` checks model status, `POST /api/predict` accepts `{"text":"जलवायु परिवर्तन गंभीर है"}`. The website uses saved translations and an external service for new input by default; do not enter private text. See TRANSLATION.md for local NLLB and official API configuration. The Colab API tests mock translation; check live translation separately.

## Full training (internet required)
Install pinned training dependencies. GPU steps can be run in Colab; see `notebooks/colab_train.ipynb`.

```bash
python -m pip install -r requirements-train.txt
python -m src.build_hindi
python -m src.build_bengali
python -m src.build_dataset
python -m src.eda
python -m src.baselines
python -m src.translate_nllb
python -m src.baselines --english
python -m src.select_final_model
python -m src.error_analysis
python -m src.embed_smote
python -m src.finetune --model muril --seeds 42 1 2
python -m src.finetune --model xlmr --seeds 42 1 2
python -m src.ensemble
python -m src.finetune --model mbert --seeds 42 1 2
python -m src.check_memory
python -m src.make_report
python -m pytest -q
```

If Hugging Face download fails, download [dataset.csv](https://huggingface.co/datasets/ciol-research/Dhoroni/resolve/main/dataset.csv) in your browser and run `python -m src.build_bengali --csv /path/to/dataset.csv`. Source schema: Title, Stance Detection. Positive→Favour, Negative→Against, Neutral and Problematic→None. Audit source labels: environmental stance is not necessarily stance toward the fixed climate claim. The Hindi rows are LLM-authored template-based examples, explicitly synthetic. See `data/DATA_CARD.md`.

Only for the delivered Hindi-only preview, the commands above for dataset, EDA, baseline, final model and error analysis accept `--preview`; do not mix preview and full outputs. `--fast` on embeddings/fine-tuning reduces batch/epochs for smoke testing; it is not the full evaluation. Do not substitute fast results for final experiments. Offline NLLB dataset translation is separate from the lightweight website translation backends described in TRANSLATION.md. After installing training requirements on Colab, remove torchvision if its incompatible binary raises the torchvision::nms error; restart the session only after backing up.

## Method and validation
Split first by language+label, 70/15/15. Five-fold model comparison on the 85% development set keeps the test set independent. Word 1–2 and character 2–5 TF-IDF, logistic regression, none/class-weight/SMOTE. Standardised frozen MuRIL and XLM-R mean-pooled embeddings with LR/MLP compare SMOTE variants. End-to-end fine-tuning uses weighted loss, 4 epochs and validation-only epoch selection, with equal-probability ensemble. English-view and native+English baselines evaluate the translation aid. The lightweight native TF-IDF model is selected by development CV among the three native candidates, then refit on development and evaluated on test. Transformer test results are separately reported, not used for deployment selection. Re-running against the same test data for exploratory tuning compromises independence; freeze the protocol before evaluating. No SMOTE is applied to held-out data.

## Results
The final results are in `results/results.csv`. Regenerate the report with `python -m src.make_report`. Development CV and held-out test scores must be distinguished. Synthetic Hindi templates and the proxy Bengali mapping limit generalisation. The results page reads saved results, not hard-coded scores.

## Files
- `app.py`, `templates/`, `static/`: Flask website and API.
- `src/`: data, preprocessing, EDA, classical and transformer experiments, English translation, evaluation, reporting.
- `data/`: dataset card, raw Hindi, sampled Bengali, full processed data, splits and translation cache.
- `models/`: lightweight inference artifact and metadata; preview isolated.
- `results/`: experiment CSVs, predictions, figures and challenge slices.
- `notebooks/`: Colab GPU training workflow.
- `report/`: report, individual contribution checklist and viva.
- `tests/`: preprocessing, data leakage, model inference and HTTP tests.

## Deployment
See DEPLOY.md. GitHub and Render require your account and explicit actions; no public deployment has occurred.

## References
1. Wasi et al. (2024), Dhoroni: Exploring Bengali Climate Change and Environmental Views with a Multi-Perspective News Dataset and Natural Language Processing, https://arxiv.org/abs/2410.17225; https://doi.org/10.5281/zenodo.13695110.
2. Khanuja et al. (2021), MuRIL: Multilingual Representations for Indian Languages, https://arxiv.org/abs/2103.10730.
3. Conneau et al. (2020), Unsupervised Cross-lingual Representation Learning at Scale, https://arxiv.org/abs/1911.02116.
4. Chawla et al. (2002), SMOTE: Synthetic Minority Over-sampling Technique, https://doi.org/10.1613/jair.953.
5. Mohammad et al. (2016), SemEval-2016 Task 6: Detecting Stance in Tweets, https://aclanthology.org/S16-1003/.
6. imbalanced-learn documentation, https://imbalanced-learn.org/.

7. Devlin et al. (2019), BERT, https://arxiv.org/abs/1810.04805; multilingual model: https://huggingface.co/bert-base-multilingual-cased.
8. NLLB Team, No Language Left Behind, https://arxiv.org/abs/2207.04672; translation checkpoint: https://huggingface.co/facebook/nllb-200-distilled-600M.

<!-- GENERATED RESULTS -->
## Recorded results (Bilingual dataset; check pending experiments below)

| Experiment | Protocol | Macro F1 | SD | Accuracy | Against | Favour | None | Hindi | Bengali |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| finetuned_muril | held-out test (fixed validation selection) | 0.8059 | 0.0028 | 0.8200 | 0.8722 | 0.8527 | 0.6927 | 0.9560 | 0.2709 |
| native_none | development 5-fold CV | 0.8212 | 0.0092 | 0.8341 | 0.8905 | 0.8652 | 0.7078 | 0.9620 | 0.3299 |
| native_class_weight | development 5-fold CV | 0.8127 | 0.0143 | 0.8259 | 0.8689 | 0.8597 | 0.7096 | 0.9551 | 0.3466 |
| native_smote | development 5-fold CV | 0.8113 | 0.0179 | 0.8235 | 0.8742 | 0.8567 | 0.7029 | 0.9573 | 0.3440 |
| english_none | development 5-fold CV | 0.7663 | 0.0312 | 0.7835 | 0.8440 | 0.8270 | 0.6278 | 0.8920 | 0.3320 |
| native_english_none | development 5-fold CV | 0.8144 | 0.0167 | 0.8259 | 0.8968 | 0.8569 | 0.6896 | 0.9523 | 0.3221 |
| heldout_final | held-out test | 0.8002 | 0.0000 | 0.8067 | 0.9091 | 0.8343 | 0.6571 | 0.9465 | 0.2946 |
| finetuned_xlmr | held-out test (fixed validation selection) | 0.7087 | 0.0186 | 0.7244 | 0.7324 | 0.7564 | 0.6373 | 0.7914 | 0.3132 |
| ensemble | held-out test (fixed validation selection) | 0.7236 | 0.0108 | 0.7378 | 0.7467 | 0.7687 | 0.6554 | 0.8201 | 0.3069 |
| finetuned_mbert | held-out test (fixed validation selection) | 0.8158 | 0.0077 | 0.8200 | 0.9025 | 0.8450 | 0.6998 | 0.9778 | 0.3089 |
| muril_lr_none | development 5-fold CV | 0.7699 | 0.0121 | 0.7718 | 0.8400 | 0.8016 | 0.6682 | 0.9691 | 0.3326 |
| muril_lr_class_weight | development 5-fold CV | 0.7654 | 0.0133 | 0.7671 | 0.8327 | 0.7970 | 0.6665 | 0.9669 | 0.3332 |
| muril_lr_smote | development 5-fold CV | 0.7639 | 0.0186 | 0.7671 | 0.8277 | 0.8003 | 0.6638 | 0.9645 | 0.3347 |
| muril_lr_borderline_smote | development 5-fold CV | 0.7574 | 0.0183 | 0.7588 | 0.8268 | 0.7909 | 0.6545 | 0.9597 | 0.3306 |
| muril_lr_smote_tomek | development 5-fold CV | 0.7574 | 0.0123 | 0.7576 | 0.8299 | 0.7895 | 0.6528 | 0.9669 | 0.3290 |
| muril_mlp_none | development 5-fold CV | 0.7937 | 0.0180 | 0.7918 | 0.8930 | 0.8185 | 0.6694 | 0.9858 | 0.3179 |
| muril_mlp_class_weight | development 5-fold CV | 0.7894 | 0.0218 | 0.7871 | 0.8848 | 0.8128 | 0.6707 | 0.9882 | 0.3196 |
| muril_mlp_smote | development 5-fold CV | 0.7878 | 0.0204 | 0.7847 | 0.8848 | 0.8095 | 0.6693 | 0.9858 | 0.3213 |
| muril_mlp_borderline_smote | development 5-fold CV | 0.7870 | 0.0195 | 0.7835 | 0.8795 | 0.8090 | 0.6726 | 0.9882 | 0.3261 |
| muril_mlp_smote_tomek | development 5-fold CV | 0.7878 | 0.0130 | 0.7859 | 0.8821 | 0.8113 | 0.6699 | 0.9882 | 0.3159 |
| xlmr_lr_none | development 5-fold CV | 0.7471 | 0.0140 | 0.7459 | 0.8393 | 0.7779 | 0.6241 | 0.9218 | 0.3239 |
| xlmr_lr_class_weight | development 5-fold CV | 0.7426 | 0.0137 | 0.7424 | 0.8280 | 0.7754 | 0.6245 | 0.9170 | 0.3397 |
| xlmr_lr_smote | development 5-fold CV | 0.7432 | 0.0152 | 0.7424 | 0.8307 | 0.7745 | 0.6244 | 0.9170 | 0.3397 |
| xlmr_lr_borderline_smote | development 5-fold CV | 0.7430 | 0.0195 | 0.7435 | 0.8283 | 0.7794 | 0.6213 | 0.9144 | 0.3580 |
| xlmr_lr_smote_tomek | development 5-fold CV | 0.7421 | 0.0162 | 0.7424 | 0.8271 | 0.7784 | 0.6208 | 0.9168 | 0.3439 |
| xlmr_mlp_none | development 5-fold CV | 0.8022 | 0.0218 | 0.8012 | 0.8875 | 0.8245 | 0.6946 | 0.9786 | 0.3337 |
| xlmr_mlp_class_weight | development 5-fold CV | 0.7981 | 0.0230 | 0.7976 | 0.8797 | 0.8229 | 0.6916 | 0.9786 | 0.3357 |
| xlmr_mlp_smote | development 5-fold CV | 0.7958 | 0.0205 | 0.7953 | 0.8830 | 0.8218 | 0.6827 | 0.9763 | 0.3536 |
| xlmr_mlp_borderline_smote | development 5-fold CV | 0.7971 | 0.0292 | 0.7976 | 0.8829 | 0.8270 | 0.6814 | 0.9714 | 0.3595 |
| xlmr_mlp_smote_tomek | development 5-fold CV | 0.8002 | 0.0235 | 0.8000 | 0.8821 | 0.8238 | 0.6948 | 0.9786 | 0.3356 |

Pending: none.


## Open-text demo update

The website now defaults to a separate claim-aligned model trained on 297 AI-authored examples. The original 1,000-row experiment results and model are preserved; the original scores are not scores of this new model. See `GENERALIZATION.md` and `results/open_text_evaluation.json` for the separately measured 60-example synthetic development challenge, limitations and how to switch to the original model. Live translation and actual Render deployment still need verification.

### Negation-aware demo update
The website includes a small explicit-climate-claim rule layer (`src/negation.py`). See GENERALIZATION.md for limitations and decision provenance. The Results page retains the historical model-only scores. No additional dependencies or training are needed. Rule-adjusted predictions are labelled, and original classifier probabilities are shown separately.

## Optional contextual inference upgrade

See [CONTEXTUAL.md](CONTEXTUAL.md) for setup with Ollama (local) or Gemini (cloud), explicit yes/no interpretation, and a reproducible diagnostic. No further training is required for the existing research model. Contextual accuracy and live API behavior are not yet measured; original results remain unchanged. The mode is off by default unless a Gemini key is configured.


### Decision-priority correction
The contextual model can disagree with the scoped rules. For a narrow explicit final assertion, a conflicting contextual answer is overridden by the scoped rule; both decisions are recorded and the output is flagged for review. Complex, conditional, quoted and ambiguous examples do not receive this new override. The original classifier probabilities and word contributions are collapsed under diagnostic details for non-classifier decisions. The original research results and model weights are unchanged. Regression tests simulate wrong contextual answers, including both Favour and None for a Hinglish denial. 81 tests passed and the Flask module was skipped in the review environment; live Ollama, browser and translation behavior still require testing. This does not guarantee arbitrary-input accuracy.
