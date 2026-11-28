# Completed archive audit
- 1,000 rows (500 Hindi synthetic, 500 Bengali Dhoroni); 1,000 nonempty translations with matching SHA-256 hashes.
- 30 unique recorded experiments. All recorded mean metrics and Macro F1 standard deviations were independently recomputed from exported predictions and matched. Fold/test indices and labels match the dataset and split files.
- Final model: native TF-IDF Logistic Regression, 608440 bytes, 150 held-out test rows; metadata and results files included.
- The student previously reported 24 passing tests in Colab. In the review environment, 19 passed and the Flask module was skipped because Flask was unavailable. Live translation and Render remain unverified.
- GPU checkpoints and embeddings are not included in this export; predictions and metrics are included. The original updated execution notebook was not provided; a corrected reproduction notebook is supplied instead. No GPU experiments or translations were rerun during review.
- The report, README, deployment notes and About page were corrected to reflect the actual saved dataset and results, NLLB offline translation and mBERT. Original measured files were retained.
- Before submission: review at least 50 Hindi and 50 Bengali examples for claim labels, review translations, acknowledge limitations, enter personal details and GitHub/Render URLs, verify website and live translation, verify upstream licence notice and course rules for solo submission.

- Translation repair: 25 tests passed and the Flask test module was skipped in the packaging environment. Exact demonstration input returned Favour and the English sentence; new-input online and local backends were tested with mocks only. Actual live network calls and local NLLB model loading remain to be tested. Original training metrics and model unchanged.


## Open-text demo update

The website now defaults to a separate claim-aligned model trained on 297 AI-authored examples. The original 1,000-row experiment results and model are preserved; the original scores are not scores of this new model. See `GENERALIZATION.md` and `results/open_text_evaluation.json` for the separately measured 60-example synthetic development challenge, limitations and how to switch to the original model. Live translation and actual Render deployment still need verification.

## Negation-aware demo update
48 tests passed, 1 Flask test module skipped in the review environment (Flask not installed). The targeted tests cover positive/negative pairs, rejection of ignoring climate change, and rule non-application on selected ambiguous inputs. Browser testing, live translation, public deployment and independent evaluation of the hybrid remain unverified. Original trained models and research outputs are unchanged.

## Contextual upgrade

68 automated tests passed; one Flask module skipped in the review environment. Contextual HTTP requests were mocked, not executed against live Ollama or Gemini. A 30-case authored challenge and evaluation runner are included; results remain pending until the user configures and runs a live model. Research metrics were not changed. See CONTEXTUAL.md.


### Decision-priority correction
The contextual model can disagree with the scoped rules. For a narrow explicit final assertion, a conflicting contextual answer is overridden by the scoped rule; both decisions are recorded and the output is flagged for review. Complex, conditional, quoted and ambiguous examples do not receive this new override. The original classifier probabilities and word contributions are collapsed under diagnostic details for non-classifier decisions. The original research results and model weights are unchanged. Regression tests simulate wrong contextual answers, including both Favour and None for a Hinglish denial. 81 tests passed and the Flask module was skipped in the review environment; live Ollama, browser and translation behavior still require testing. This does not guarantee arbitrary-input accuracy.
