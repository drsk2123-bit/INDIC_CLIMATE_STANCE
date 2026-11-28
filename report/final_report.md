# Indic Climate Stance Challenge

**NLP final project report — Bilingual dataset; experiment status below**

Student: [enter your name and roll number]  
Course: Natural Language Processing  
Repository: [insert actual GitHub URL]  
Deployment: [insert actual Render URL only after successful deployment]

## Abstract
This project studies stance toward the fixed claim that climate change and global warming is a serious concern. It compares sparse lexical features and imbalance-handling strategies, with frozen multilingual embeddings, fine-tuned transformers and an English translation view. A small linear model is packaged for CPU inference. The currently measured dataset contains 1000 rows; the selected model obtained development Macro F1 0.8212 and held-out Macro F1 0.8002. The figures reflect the recorded bilingual dataset and protocol. No pending experiment is assigned an invented score.

## 1. Introduction and objectives
Stance differs from sentiment: negative emotion about flooding can indicate agreement with the climate concern, whereas positive emotion about an unusually warm winter might indicate disagreement. The labels Favour, Against and None represent support, denial/downplaying, and absence of a clear stance. Hindi and Bengali can contain native scripts, Roman transliteration, English code-mixing, emojis, spelling variation and sarcasm. The objectives are to build a reproducible 1,000-row dataset, measure the benefit of SMOTE, compare multilingual representations, use an English translation view and deploy a small interactive classifier. Macro F1 gives the minority class equal importance in the overall metric.

## 2. Dataset and provenance
The target dataset is 500 Hindi plus 500 Bengali examples. All Hindi examples were generated synthetically with LLM-authored sentence patterns and topic combinations; they are not real tweets or human annotations. The Bengali data source is Dhoroni, an MIT-licensed dataset of annotated Bengali environmental news. Use its Title column and map Positive to Favour, Negative to Against, Neutral and Problematic to None. This mapping is only a proxy: a negative environmental article is not necessarily denial of global warming, so an audit is required. No Bengali headlines were invented to fill a missing dataset. The recorded dataset statistics below show whether Bengali data are present.

Recorded dataset statistics:
- Total: 1000; languages: {'bn': 500, 'hi': 500}; sources: {'dhoroni': 500, 'synthetic-llm': 500}.
- Class counts: {'Favour': 512, 'None': 291, 'Against': 197}; style counts: {'': 500, 'Devanagari': 126, 'Code-mixed': 126, 'Roman': 126, 'Sarcasm': 122}.
- Normalised duplicates: 0; missing texts: 0.
- By-language statistics: {'bn': {'rows': 500, 'mean_words': 6.756, 'mean_chars': 46.33, 'vocabulary': 1979, 'mean_latin_letter_share': 0.0008242424242424243, 'latin_share_over_20_percent': 0.002, 'mixed_native_and_latin_share': 0.004, 'emoji_share': 0.0, 'hashtag_share': 0.0}, 'hi': {'rows': 500, 'mean_words': 10.77, 'mean_chars': 55.786, 'vocabulary': 880, 'mean_latin_letter_share': 0.46597222437708813, 'latin_share_over_20_percent': 0.608, 'mixed_native_and_latin_share': 0.316, 'emoji_share': 0.06, 'hashtag_share': 0.012}}.
- Training-only class counts before SMOTE: {'Against': 139, 'Favour': 358, 'None': 203}; after SMOTE: {'Against': 358, 'Favour': 358, 'None': 358}.

See `results/eda/eda_summary.json` for top words, vocabulary, length, code-mixing and hashtags. Figures are saved alongside the summary. The data card documents the generation method and remaining risks. Review at least 50 random Hindi rows and 50 Bengali headlines against the fixed claim before submission.

## 3. Methodology and experiment design
### 3.1 Preprocessing
Apply Unicode NFC, whitespace normalization, Latin lowercasing, URL and mention placeholders, hashtag word retention, repeated-character compression and optional emoji tokens. Preserve negation and punctuation that can carry stance. The same normalization function is used in the training vectorizer and inference. The source dataset is split by language and label into 70% train, 15% validation and 15% test. Five-fold CV is conducted only on the combined development partition. This design prevents the final test from influencing feature fitting, SMOTE or model selection.

### 3.2 Classical models
A union of word unigrams/bigrams and character 2–5 grams is fitted within each fold. Logistic regression predicts the three classes. Compare unweighted loss, balanced class weights and SMOTE. The imbalanced-learn pipeline performs fit-resample only on training features, not validation or test. SMOTE interpolates feature vectors between minority examples and adapts the number of neighbours to the smallest training class. Sparse TF-IDF interpolation may create unrealistic fractional lexical combinations. The training-only before/after chart demonstrates the actual resampling effect, not a resampled test distribution.

### 3.3 Embeddings and fine-tuning
Frozen MuRIL and XLM-R encode each normalized text with mean pooling over unmasked tokens (maximum length 128). Scaling occurs inside each training fold. Logistic regression and a small MLP compare none, weights, SMOTE, BorderlineSMOTE and SMOTE-Tomek. BorderlineSMOTE focuses on samples near a class boundary; SMOTE-Tomek removes selected overlapping nearest-neighbour pairs after oversampling. For end-to-end fine-tuning, class-weighted cross-entropy, AdamW (2e-5), batch size 16, four epochs and 10% warmup are used for MuRIL, XLM-R and mBERT (seeds 42, 1, 2). The best epoch is selected only by validation Macro F1. Equal averaging combines MuRIL and XLM-R class probabilities; mBERT is an independent comparator. Transformer weights and embeddings stay outside the web service. Fixed seeds support repeatability, not absolute determinism.

### 3.4 English view
The original GoogleTranslator batch attempt failed in Colab. The recorded offline English views use NLLB-200 distilled 600M, with hin_Deva or ben_Beng selected by dataset language and eng_Latn as the target. The cache is keyed by text hash. Roman-script and mixed-script translation quality is uncertain. The revised website reuses exact-match offline NLLB translations, includes four manually translated demonstration examples, and uses optional Google Cloud Translation or the public MyMemory API for new text. An optional local NLLB mode is provided for research use on sufficiently powerful computers; it is not enabled on the free Render service. Live providers may fail or be rate limited. Native-only, English-only and concatenated native+English representations use comparable development folds. Untranslated English-view examples are empty rather than silently substituted with native text. Translation may obscure negation, transliteration or sarcasm. A nonempty translation is not proof of linguistic correctness. Current cache status: {'total': 1000, 'failures': 0, 'backend': 'facebook/nllb-200-distilled-600M'}

### 3.5 Evaluation and deployment selection
Macro F1 averages the three per-class F1 values; accuracy counts overall correct labels. Also report Against F1, Favour F1, None F1 and per-language Macro F1. Standard deviations describe fold or seed variation, not confidence intervals. The lightweight native model is chosen by development CV among the three native candidates, then refitted on development data and tested. Transformer test results are separate from deployment selection. Confusion matrices, most confident errors, and challenge-slice scores provide diagnostic evidence. Small slices below 15 rows are flagged unreliable.

## 4. Implementation and deployment
The repository includes data preparation, training/evaluation scripts, tests, Flask templates, responsive CSS/JS, a JSON prediction API and a Render Blueprint. `src/inference.py` loads only a serialized scikit-learn pipeline; training-only SMOTE is removed from the inference pipeline. For input text the system detects script heuristically, predicts stance and probabilities, requests English translation, and exposes positive linear word/phrase contributions. These contributions are associations with a class logit, not causal explanations. The Results page reads recorded outputs and marks missing experiments as pending. `/healthz` reports whether a model is loaded; `/api/predict` validates the input. The model size recorded is 608,440 bytes. The packaged predictor is not a verified public Render service. To complete deployment, install web dependencies, verify HTTP routes, real translation and memory, push to your GitHub repository and create a Render service with the included blueprint.

## 5. Results and analysis
**Scope: Bilingual dataset; experiment status below.** CV and test numbers are distinct protocols. All values below come from experiment CSVs. A blank means unavailable, not zero.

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

The SMOTE minus no-handling CV Macro F1 difference is -0.0099, and the Against F1 difference is -0.0163. Interpret the measured change alongside class imbalance and sample size; improvement is not assumed. The selected model is `native_none`. On the saved held-out results, Hindi Macro F1 is 0.9465 versus Bengali 0.2946. The severe language/source disparity limits bilingual generalisation. mBERT, MuRIL, XLM-R and the two-model ensemble are reported independently in the table. The additional mBERT comparison was added after earlier experiments on the same split, so these are exploratory comparisons, not fresh independent confirmation. There were 29 errors among 150 held-out rows. Confusion pairs: [{'actual': 'None', 'predicted': 'Favour', 'n': 21}, {'actual': 'Against', 'predicted': 'Favour', 'n': 4}, {'actual': 'Favour', 'predicted': 'None', 'n': 3}, {'actual': 'Favour', 'predicted': 'Against', 'n': 1}]. Review `errors.csv` and `confusion_matrix.png` rather than drawing broad conclusions from a small number of mistakes.

Challenge slices:
- negation: n=32, Macro F1=0.746 (descriptive)
- code_mixed: n=28, Macro F1=1.000 (descriptive)
- short_<=8_words: n=76, Macro F1=0.671 (descriptive)
- long_>8_words: n=74, Macro F1=0.893 (descriptive)
- language:bn: n=75, Macro F1=0.295 (descriptive)
- language:hi: n=75, Macro F1=0.947 (descriptive)
- style:unspecified: n=75, Macro F1=0.295 (descriptive)
- style:Code-mixed: n=21, Macro F1=1.000 (descriptive)
- style:Sarcasm: n=16, Macro F1=1.000 (descriptive)
- style:Devanagari: n=18, Macro F1=0.824 (descriptive)
- style:Roman: n=20, Macro F1=0.944 (descriptive)

Pending experiments: none of the expected experiment identifiers are missing. Do not compare an unrun model to a measured baseline or claim a gain from English translation/ensembling without evidence.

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


## Open-text demo update

The website now defaults to a separate claim-aligned model trained on 297 AI-authored examples. The original 1,000-row experiment results and model are preserved; the original scores are not scores of this new model. See `GENERALIZATION.md` and `results/open_text_evaluation.json` for the separately measured 60-example synthetic development challenge, limitations and how to switch to the original model. Live translation and actual Render deployment still need verification.
