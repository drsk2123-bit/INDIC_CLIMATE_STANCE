from pathlib import Path
import json
from src.common import ROOT,RESULTS,read

def render_table(rows):
    keys=['macro_f1_mean','macro_f1_std','accuracy','f1_Against','f1_Favour','f1_None','macro_f1_hi','macro_f1_bn'];lines=['| Experiment | Protocol | Macro F1 | SD | Accuracy | Against | Favour | None | Hindi | Bengali |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows.to_dict('records'):
        lines.append('| '+ ' | '.join([r['experiment'],r['protocol']]+[f'{float(r[k]):.4f}' if r.get(k) not in ('',None) else '—' for k in keys])+' |')
    return '\n'.join(lines)

def run():
    preview=not (RESULTS/'results.csv').exists();out=RESULTS/'preview' if preview else RESULTS
    rows=read(out/'results.csv');eda=json.loads((out/'eda/eda_summary.json').read_text());err=json.loads((out/'error_summary.json').read_text());meta=json.loads((ROOT/'models'/('preview' if preview else '')/'metadata.json').read_text()); table=render_table(rows)
    tr=eda['smote_train_counts']; scope='Hindi-only diagnostic preview — bilingual project incomplete' if preview else 'Bilingual dataset; experiment status below';existing=set(rows.experiment); expected=['native_none','native_class_weight','native_smote','english_none','native_english_none']+[f'{m}_{a}_{h}' for m in ['muril','xlmr'] for a in ['lr','mlp'] for h in ['none','class_weight','smote','borderline_smote','smote_tomek']]+['finetuned_muril','finetuned_xlmr','finetuned_mbert','ensemble','heldout_final'];pending=[x for x in expected if x not in existing]; slices=read(out/'slices.csv'); slice_text='\n'.join(f'- {r.slice}: n={r.n}, Macro F1={float(r.macro_f1):.3f} ({r.reliability})' if r.macro_f1!='' else f'- {r.slice}: n={r.n}, no score ({r.reliability})' for r in slices.itertuples()); translation=(out/'translation_summary.json');translation_text=str(json.loads(translation.read_text())) if translation.exists() else 'Not executed: external translation dependency unavailable in the packaging environment.'
    native=rows[rows.experiment.isin(['native_none','native_class_weight','native_smote'])].set_index('experiment');delta=float(native.loc['native_smote','macro_f1_mean'])-float(native.loc['native_none','macro_f1_mean']); against_delta=float(native.loc['native_smote','f1_Against'])-float(native.loc['native_none','f1_Against']);
    report=f'''# Indic Climate Stance Challenge

**NLP final project report — {scope}**

Student: [enter your name and roll number]  
Course: Natural Language Processing  
Repository: [insert actual GitHub URL]  
Deployment: [insert actual Render URL only after successful deployment]

## Abstract
This project studies stance toward the fixed claim that climate change and global warming is a serious concern. It compares sparse lexical features and imbalance-handling strategies, with frozen multilingual embeddings, fine-tuned transformers and an English translation view. A small linear model is packaged for CPU inference. The currently measured dataset contains {eda['total']} rows; the selected model obtained development Macro F1 {meta['cv_macro_f1']:.4f} and held-out Macro F1 {meta['test_metrics']['macro_f1']:.4f}. {'These are synthetic Hindi-only diagnostics, not final bilingual results.' if preview else 'The figures reflect the recorded bilingual dataset and protocol.'} No pending experiment is assigned an invented score.

## 1. Introduction and objectives
Stance differs from sentiment: negative emotion about flooding can indicate agreement with the climate concern, whereas positive emotion about an unusually warm winter might indicate disagreement. The labels Favour, Against and None represent support, denial/downplaying, and absence of a clear stance. Hindi and Bengali can contain native scripts, Roman transliteration, English code-mixing, emojis, spelling variation and sarcasm. The objectives are to build a reproducible 1,000-row dataset, measure the benefit of SMOTE, compare multilingual representations, use an English translation view and deploy a small interactive classifier. Macro F1 gives the minority class equal importance in the overall metric.

## 2. Dataset and provenance
The target dataset is 500 Hindi plus 500 Bengali examples. All Hindi examples were generated synthetically with LLM-authored sentence patterns and topic combinations; they are not real tweets or human annotations. The Bengali data source is Dhoroni, an MIT-licensed dataset of annotated Bengali environmental news. Use its Title column and map Positive to Favour, Negative to Against, Neutral and Problematic to None. This mapping is only a proxy: a negative environmental article is not necessarily denial of global warming, so an audit is required. No Bengali headlines were invented to fill a missing dataset. The recorded dataset statistics below show whether Bengali data are present.

Recorded dataset statistics:
- Total: {eda['total']}; languages: {eda['language']}; sources: {eda['source']}.
- Class counts: {eda['classes']}; style counts: {eda['style']}.
- Normalised duplicates: {eda['duplicates']}; missing texts: {eda['missing_text']}.
- By-language statistics: {eda['by_language']}.
- Training-only class counts before SMOTE: {tr['before']}; after SMOTE: {tr['after']}.

See `{'results/preview' if preview else 'results'}/eda/eda_summary.json` for top words, vocabulary, length, code-mixing and hashtags. Figures are saved alongside the summary. The data card documents the generation method and remaining risks. Review at least 50 random Hindi rows and 50 Bengali headlines against the fixed claim before submission.

## 3. Methodology and experiment design
### 3.1 Preprocessing
Apply Unicode NFC, whitespace normalization, Latin lowercasing, URL and mention placeholders, hashtag word retention, repeated-character compression and optional emoji tokens. Preserve negation and punctuation that can carry stance. The same normalization function is used in the training vectorizer and inference. The source dataset is split by language and label into 70% train, 15% validation and 15% test. Five-fold CV is conducted only on the combined development partition. This design prevents the final test from influencing feature fitting, SMOTE or model selection.

### 3.2 Classical models
A union of word unigrams/bigrams and character 2–5 grams is fitted within each fold. Logistic regression predicts the three classes. Compare unweighted loss, balanced class weights and SMOTE. The imbalanced-learn pipeline performs fit-resample only on training features, not validation or test. SMOTE interpolates feature vectors between minority examples and adapts the number of neighbours to the smallest training class. Sparse TF-IDF interpolation may create unrealistic fractional lexical combinations. The training-only before/after chart demonstrates the actual resampling effect, not a resampled test distribution.

### 3.3 Embeddings and fine-tuning
Frozen MuRIL and XLM-R encode each normalized text with mean pooling over unmasked tokens (maximum length 128). Scaling occurs inside each training fold. Logistic regression and a small MLP compare none, weights, SMOTE, BorderlineSMOTE and SMOTE-Tomek. BorderlineSMOTE focuses on samples near a class boundary; SMOTE-Tomek removes selected overlapping nearest-neighbour pairs after oversampling. For end-to-end fine-tuning, class-weighted cross-entropy, AdamW (2e-5), batch size 16, four epochs and 10% warmup are used for MuRIL, XLM-R and mBERT (seeds 42, 1, 2). The best epoch is selected only by validation Macro F1. Equal averaging combines MuRIL and XLM-R class probabilities; mBERT is an independent comparator. Transformer weights and embeddings stay outside the web service. Fixed seeds support repeatability, not absolute determinism.

### 3.4 English view
The original GoogleTranslator batch attempt failed in Colab. The recorded offline English views use NLLB-200 distilled 600M, with hin_Deva or ben_Beng selected by dataset language and eng_Latn as the target. The cache is keyed by text hash. Roman-script and mixed-script translation quality is uncertain. The revised website reuses exact-match offline NLLB translations, includes four manually translated demonstration examples, and uses optional Google Cloud Translation or the public MyMemory API for new text. An optional local NLLB mode is provided for research use on sufficiently powerful computers; it is not enabled on the free Render service. Live providers may fail or be rate limited. Native-only, English-only and concatenated native+English representations use comparable development folds. Untranslated English-view examples are empty rather than silently substituted with native text. Translation may obscure negation, transliteration or sarcasm. A nonempty translation is not proof of linguistic correctness. Current cache status: {translation_text}

### 3.5 Evaluation and deployment selection
Macro F1 averages the three per-class F1 values; accuracy counts overall correct labels. Also report Against F1, Favour F1, None F1 and per-language Macro F1. Standard deviations describe fold or seed variation, not confidence intervals. The lightweight native model is chosen by development CV among the three native candidates, then refitted on development data and tested. Transformer test results are separate from deployment selection. Confusion matrices, most confident errors, and challenge-slice scores provide diagnostic evidence. Small slices below 15 rows are flagged unreliable.

## 4. Implementation and deployment
The repository includes data preparation, training/evaluation scripts, tests, Flask templates, responsive CSS/JS, a JSON prediction API and a Render Blueprint. `src/inference.py` loads only a serialized scikit-learn pipeline; training-only SMOTE is removed from the inference pipeline. For input text the system detects script heuristically, predicts stance and probabilities, requests English translation, and exposes positive linear word/phrase contributions. These contributions are associations with a class logit, not causal explanations. The Results page reads recorded outputs and marks missing experiments as pending. `/healthz` reports whether a model is loaded; `/api/predict` validates the input. The model size recorded is {meta['model_bytes']:,} bytes. The packaged predictor is not a verified public Render service. To complete deployment, install web dependencies, verify HTTP routes, real translation and memory, push to your GitHub repository and create a Render service with the included blueprint.

## 5. Results and analysis
**Scope: {scope}.** CV and test numbers are distinct protocols. All values below come from experiment CSVs. A blank means unavailable, not zero.

{table}

The SMOTE minus no-handling CV Macro F1 difference is {delta:+.4f}, and the Against F1 difference is {against_delta:+.4f}. {'The Hindi-only dataset is almost balanced by construction, so little change from SMOTE is expected. Template patterns recur across splits and can substantially inflate scores.' if preview else 'Interpret the measured change alongside class imbalance and sample size; improvement is not assumed.'} The selected model is `{meta['selection']}`. {'On the saved held-out results, Hindi Macro F1 is '+format(meta['test_metrics']['macro_f1_hi'],'.4f')+' versus Bengali '+format(meta['test_metrics']['macro_f1_bn'],'.4f')+'. The severe language/source disparity limits bilingual generalisation. mBERT, MuRIL, XLM-R and the two-model ensemble are reported independently in the table. The additional mBERT comparison was added after earlier experiments on the same split, so these are exploratory comparisons, not fresh independent confirmation.' if not preview else ''} There were {err['errors']} errors among {err['test_rows']} held-out rows. Confusion pairs: {err['pairs']}. Review `errors.csv` and `confusion_matrix.png` rather than drawing broad conclusions from a small number of mistakes.

Challenge slices:
{slice_text}

Pending experiments: {', '.join(pending) if pending else 'none of the expected experiment identifiers are missing'}. Do not compare an unrun model to a measured baseline or claim a gain from English translation/ensembling without evidence.

## 6. Challenges
Implicit stance lacks obvious climate keywords; negation can reverse literal polarity; sarcasm requires identifying its target. Roman spelling varies across speakers and scripts. Dhoroni is news, whereas synthetic Hindi imitates informal comments, confounding language with domain. The minority class can be semantically heterogeneous. External translation, model downloads and GPU resources are required for the full experiment suite. Resource-limited deployment favors a compact native model over a transformer.

## 7. Limitations
The Hindi dataset is generated, patterned, and not independently annotated. Exact and character-similarity filters do not guarantee semantic independence. The Bengali mapping is not a validated fixed-claim annotation scheme. Roman Bengali and real-world tweets are underrepresented. Translation is imperfect. Probabilities are not calibrated and outputs are not truth judgments. A small held-out test can be unstable; repeated exploratory use of the same test compromises independence. No public deployment is claimed until verified. The supplied Colab screenshot recorded 24 passing tests; API tests mock live translation. Live translation and public deployment remain unverified. Preview test logs are historical, not final bilingual test evidence.

## 8. Future work
Collect consented or public, appropriately licensed and independently annotated Hindi/Bengali posts. Define annotation guidelines with examples and measure annotator agreement. Re-annotate Dhoroni against the actual fixed claim. Evaluate on independent sources, group synthetic templates in splits, test Roman Bengali and transliteration, calibrate probabilities, and compare translation providers. Use a larger independent final test and report uncertainty. Improve deployment monitoring and translation latency.

## 9. Individual contribution
This is configured as a solo project. The generated package is a starting implementation, not a claim that the student personally completed every activity. The student should audit the dataset, execute outstanding experiments, verify and deploy the site, review the report, and record actual work in `contributions.md`. No fictional team roles or GitHub contributions are claimed.

## References
See the references in README: Dhoroni (Wasi et al., 2024), MuRIL (Khanuja et al., 2021), XLM-R (Conneau et al., 2020), SMOTE (Chawla et al., 2002), SemEval-2016 Task 6 (Mohammad et al.), and imbalanced-learn documentation.
'''
    (ROOT/'report/final_report.md').write_text(report,encoding='utf-8')
    path=ROOT/'README.md';s=path.read_text(encoding='utf-8');s=s.split('\n<!-- GENERATED RESULTS -->')[0];path.write_text(s+'\n<!-- GENERATED RESULTS -->\n## Recorded results ('+scope+')\n\n'+table+'\n\nPending: '+(', '.join(pending) or 'none')+'.\n',encoding='utf-8')
if __name__=='__main__':run()
