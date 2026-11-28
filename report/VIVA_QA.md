# Viva preparation — 25 questions

1. **What is the problem?** Predict stance toward the fixed claim that climate change and global warming is a serious concern in Hindi and Bengali.
2. **What are the labels?** Favour supports the claim, Against denies/downplays it, None has no clear stance.
3. **How is stance different from sentiment?** Sentiment is emotional tone; stance is agreement with a specific claim. Angry criticism of climate inaction can be Favour.
4. **Why Macro F1?** It averages the per-class F1 scores equally, so a majority class cannot dominate the metric.
5. **What is F1?** The harmonic mean of precision and recall, 2PR/(P+R).
6. **Why report Against separately?** A minority class may be poorly predicted even when aggregate accuracy looks high.
7. **What is SMOTE?** It generates synthetic minority feature vectors by interpolating between nearby minority examples.
8. **Why SMOTE only on training folds?** Resampling before splitting can make related synthetic and original samples leak into validation/test and inflate scores.
9. **Why not SMOTE on raw text?** Text strings are not numeric vectors; interpolating representations is possible but does not generate meaningful sentences.
10. **Why try embedding SMOTE?** Dense embeddings may preserve semantic neighbourhoods better than sparse lexical vectors; this is a hypothesis, not a guaranteed gain.
11. **What is BorderlineSMOTE?** An oversampling method emphasizing minority examples near decision boundaries.
12. **What is SMOTE-Tomek?** SMOTE followed by cleaning overlapping nearest-neighbour Tomek pairs.
13. **What are class weights?** Larger loss penalties for underrepresented classes, without generating new data.
14. **What is TF-IDF?** Term frequency times inverse document frequency, emphasizing words or n-grams informative within a corpus.
15. **Why character n-grams?** They capture fragments useful for spelling variation, morphology and Roman transliteration.
16. **What is MuRIL?** A pretrained multilingual Indian-language transformer; we use frozen embeddings and a fine-tuning experiment.
17. **What is XLM-R?** A multilingual pretrained transformer trained using masked language modeling across many languages.
18. **What is mean pooling?** Average contextual token vectors over the non-padding tokens to obtain one vector per text.
19. **How is the best epoch chosen?** By validation Macro F1, never by held-out test scores.
20. **What does ensemble mean here?** Average corresponding class probabilities from MuRIL and XLM-R. Gains can be small when models make correlated mistakes; actual gain must be measured.
21. **Why is synthetic Hindi risky?** Reused patterns and clean wording may make held-out scores optimistic. It is not real-world language distribution.
22. **How do you use English?** Translate into English with a cached external helper and compare English-only, native-only and combined features. Translation can lose sarcasm and negation.
23. **Why is Dhoroni mapping risky?** Its environmental stance labels are not necessarily agreement with our fixed claim; the mapping needs auditing.
24. **Why deploy a linear model on Render?** A compact CPU pipeline uses much less memory than large transformers. The GPU experiments remain offline.
25. **What is actually complete?** Check the latest generated report. The bundled preview has measured Hindi-only results; Bengali download, bilingual training, translation, GPU experiments, web testing and public deployment are pending until executed. As solo student, explain only the work you actually performed.
