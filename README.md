# Small-BERT Multi-Label Emotion Classifier on GoEmotions: Reproduction and Improvement

**Course:** Deep Learning (AIC 401), Bahria University Islamabad (BSCS 7A)
**Instructor:** Ma'am Nabeela Bibi
**Students:** Syedah Wardah Batool (01-134232-239), Husna Rahman (01-134232-217)

This repository covers two assignments built on one published paper:

| Assignment | Task | Notebook |
|---|---|---|
| 02 | Reproduce the baseline model | `DLAssignment2(CodeReproduction).ipynb` |
| 03 | Implement and test an improvement | `DLAssignment03_Improvement.ipynb` |

**Baseline paper:** I. Bashynska, M. Sarafanov, O. Manikaeva, "Research and Development of a Modern Deep Learning Model for Emotional Analysis Management of Text Data," *Applied Sciences* 14(5), Art. 1952, 2024. DOI: https://doi.org/10.3390/app14051952
**Authors' code (MIT):** https://github.com/Shoomaher/sentiment-analysis

---

## Assignment 03: Proposed Improvement (current work)

### Limitation of the baseline
The baseline uses one fixed decision threshold of 0.5 for all 27 emotions. Rare or ambiguous emotions get probabilities below 0.5 and are rarely predicted. In our Assignment 2 baseline, *excitement* was never predicted (F1 = 0.000), although its ROC-AUC was 0.871, so the model ranks it reasonably and the threshold hides it.

### What we changed
Only two things differ between configurations; everything else is identical (data, split, preprocessing, head, loss, optimizer, schedule, batch size, epochs, early stopping).

| Config | Encoder | Decision rule | Purpose |
|---|---|---|---|
| **A** (baseline) | Small BERT, 2 layers | fixed 0.5 | Baseline for this comparison |
| **B** | Small BERT, 2 layers | per-emotion thresholds tuned on validation | Improvement 1 alone |
| **E** | Small BERT, 4 layers | fixed 0.5 | Improvement 2 alone |
| **F** (improved) | Small BERT, 4 layers | per-emotion thresholds tuned on validation | Both improvements |

1. **Per-emotion thresholds.** For each emotion, pick the threshold in 0.05–0.95 (step 0.01) that maximises F1 on the **validation set**, freeze the 27 thresholds, and apply them once to the test set. No retraining, no extra parameters. The test set is never used for tuning.
2. **4-layer encoder.** `google/bert_uncased_L-2_H-128_A-2` replaced by `google/bert_uncased_L-4_H-128_A-2`. Hidden size stays 128, so the head is unchanged.

B and F reuse the trained models of A and E (thresholds are applied after training), so only **8 training runs** are needed (2 encoders × 4 seeds: 42, 43, 44, 45).

### Results (single-label test set, n = 4,666, mean over 4 seeds)

| Metric | Paper | Baseline A | Improved F | Change (F − A) |
|---|---|---|---|---|
| Precision (micro) | 0.6132 | 0.6255 | 0.4889 | −0.1367 |
| Recall (micro) | 0.5566 | 0.5377 | 0.6430 | +0.1053 |
| F1 weighted | 0.5634 | 0.5509 | 0.5702 | +0.0193 |
| F1 micro | 0.5835 | 0.5782 | 0.5553 | −0.0229 |
| **F1 macro** | 0.5070 | 0.4794 | 0.5043 | **+0.0249** |
| AUC micro | 0.9361 | 0.9375 | 0.9386 | +0.0011 |
| AUC macro | 0.9136 | 0.9097 | 0.9089 | −0.0008 |

Macro-F1 for all four configurations (mean ± SD, 4 seeds):

| A (2L, 0.5) | B (2L, tuned) | E (4L, 0.5) | F (4L, tuned) |
|---|---|---|---|
| 0.4794 ± 0.0032 | 0.5014 ± 0.0091 | 0.4894 ± 0.0065 | 0.5043 ± 0.0034 |

**Key findings (mixed result, reported as measured):**
- Per-emotion thresholds improved macro-F1 in all four seeds (B − A: mean +0.0220) and raised recall, at the cost of precision and micro-F1.
- Excitement F1 rose from 0.167 to 0.353; disappointment 0.155 → 0.256; grief 0.306 → 0.380. No emotion has zero F1 in any configuration.
- The 4-layer encoder gave no reliable gain once thresholds were used (F − B: +0.0029, positive in only 2 of 4 seeds) and trains about 1.8× slower (about 50 s → 90 s per run).
- ROC-AUC is unchanged by thresholds, as expected.
- Exploratory variants (tuning on single-label validation rows, shrinkage, 4-seed ensemble) are in the report appendix; none replaces F as the main result.
- **Not tested:** Focal Loss (configs C, D from Assignment 1) and a new dataset.

### Deviation from the Assignment 2 baseline
Baseline A is closer to the authors' code than the Assignment 2 baseline, so the two differ: authors' split seed (1682284394) instead of seed 42, complete chat-word list and "/r" removal, no weight decay on biases and LayerNorm, no reshuffling of training batches between epochs, and Glorot initialisation of the dense layers. This raised baseline macro-F1 from 0.439 ± 0.015 (Assignment 2) to 0.4794 ± 0.0032. We did not isolate which change is responsible. All improvements are measured against the new baseline A, run under exactly the same conditions as B, E and F.

---

## Dataset

**GoEmotions** (Google Research), English Reddit comments, 54,263 comments, 27 emotions plus Neutral.
Source: https://github.com/google-research/google-research/tree/master/goemotions

The notebooks download `train.tsv`, `dev.tsv` and `test.tsv` automatically. **The dataset is not stored in this repository.**

Data preparation (adapted from the authors' `utils.py`): Neutral removed (38,242 comments remain), class-wise 85% training split, single-label test set, oversampling of low-frequency classes to 500 (training part only).

| Part | Comments |
|---|---|
| Train (after oversampling, 463 batches of 64) | 29,620 |
| Validation (includes multi-label comments) | 4,969 |
| Test (single-label only) | 4,666 |

Text standardisation (unidecode, placeholder removal, contraction expansion, stretched-letter reduction, chat-word expansion, character clean-up, lowercasing) is applied before tokenisation (uncased, max 128 tokens).

---

## Model and training settings (shared by all configurations)

| Component | Setting |
|---|---|
| Encoder | Small BERT, H = 128, A = 2, uncased (L = 2 for A/B, L = 4 for E/F) |
| Head | Dropout 0.4 → Dense 256 (ReLU) → Dropout 0.4 → Dense 27 (sigmoid) |
| Loss | Binary cross-entropy |
| Optimizer | AdamW, lr 3e-4, weight decay 0.01 (not on bias/LayerNorm), epsilon 1e-6 |
| Schedule | 10% linear warm-up, then linear decay |
| Batch size / epochs | 64 / up to 10 |
| Early stopping | Patience 2 on validation loss |
| Checkpoint rule | Of lowest-validation-loss epoch and last epoch, the one with higher validation macro-F1 at threshold 0.5 |
| Seeds | 42, 43, 44, 45 (seed changes initialisation and dropout, not the split) |

**Environment:** Google Colab, Tesla T4 GPU, PyTorch 2.14.1+cu130, Transformers 5.24.0. All 8 runs take about 10 minutes.

---

## How to run

### Assignment 03
1. Open `DLAssignment03_Improvement.ipynb` in Google Colab and select a **T4 GPU** runtime.
2. Choose **Runtime → Run all** (about 15 minutes). The notebook downloads GoEmotions, builds the split, trains 8 models and writes a `results/` folder.
3. Re-running on a GPU can change macro-F1 by about 0.003.

### Assignment 02 (baseline reproduction)
1. Open `DLAssignment2(CodeReproduction).ipynb` in Colab with a GPU runtime.
2. Run the cells in order: setup, data, standardisation, training and evaluation. Set `SEEDS = [42]` to run only the main run.

### Local install
```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
torch
transformers
unidecode
scikit-learn
pandas
numpy
matplotlib
```

---

## Results folder

`results(Assignment3).zip` contains the outputs of the Assignment 03 run:

- `all_runs.csv`, `summary_all_configs.csv`, `comparison_A_vs_F.csv`, `per_class_f1.csv`, `cost.csv`
- extra-variant files (thresholds on single-label validation rows, shrinkage, ensemble)
- `config_and_environment.json`
- figures (baseline vs improved, per-emotion F1)
- saved validation and test probabilities (`results/runs/`), so all numbers can be recomputed without retraining

---

## Assignment 02 result (baseline reproduction, for reference)

Single-label test set, n = 4,666, main run (seed 42, last-epoch checkpoint):

| Metric | Paper | Reproduced |
|---|---|---|
| F1 micro | 0.5835 | 0.5502 |
| F1 macro | 0.5070 | 0.4418 |
| AUC micro / macro | 0.9361 / 0.9136 | 0.9205 / 0.8814 |

Over four seeds, macro-F1 was 0.439 ± 0.015. This is a close but not exact reproduction. Differences from the paper: PyTorch/Hugging Face instead of TensorFlow Hub; Python text standardisation (shorter chat-word list, no "/r" removal in Assignment 2); unknown authors' seed; assumed weight decay, epsilon and max length; sentiment-level metrics not reproduced.

---

## Limitations
One dataset and four seeds; the test set is single-label only and does not reflect the multi-label task; thresholds are tuned on a validation set that is multi-label and small for rare emotions (e.g. grief has 9 validation rows); the paper's numbers come from a single run with an unknown seed; Focal Loss was not run; variants and ensemble are exploratory.

## Future work
Focal or asymmetric loss; thresholds chosen by cross-validation or smoothed for rare emotions; augmentation that adds new text rather than copies; larger encoders (L-4 with 256 hidden units, BERT-base); evaluation on multi-label test data and at sentiment level.

## References
1. I. Bashynska, M. Sarafanov, O. Manikaeva, *Applied Sciences* 14(5), 1952, 2024. https://doi.org/10.3390/app14051952
2. D. Demszky et al., "GoEmotions: A Dataset of Fine-Grained Emotions," ACL 2020.
3. J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," NAACL-HLT 2019.
4. I. Turc et al., "Well-Read Students Learn Better," arXiv:1908.08962, 2019.
5. I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization," ICLR 2019.
6. Shoomaher, "sentiment-analysis" (authors' code, MIT), https://github.com/Shoomaher/sentiment-analysis
7. Google Research, GoEmotions data, https://github.com/google-research/google-research/tree/master/goemotions
8. Hugging Face models `google/bert_uncased_L-2_H-128_A-2` and `google/bert_uncased_L-4_H-128_A-2`, https://huggingface.co/google
9. A. Paszke et al., PyTorch, NeurIPS 2019; T. Wolf et al., Transformers, EMNLP 2020; F. Pedregosa et al., scikit-learn, JMLR 2011.
