# Model card

Scope: Hindi synthetic + Bengali Dhoroni.

Selected by development CV: native_none.

Held-out metrics: see metadata.json.

Limitations: synthetic template patterns, news headline label/claim mismatch, domain shift, Roman Bengali underrepresentation, uncalibrated probabilities.


## Open-text demo update

The website now defaults to a separate claim-aligned model trained on 297 AI-authored examples. The original 1,000-row experiment results and model are preserved; the original scores are not scores of this new model. See `GENERALIZATION.md` and `results/open_text_evaluation.json` for the separately measured 60-example synthetic development challenge, limitations and how to switch to the original model. Live translation and actual Render deployment still need verification.
