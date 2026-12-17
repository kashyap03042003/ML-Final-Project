# Evaluating Machine Learning Robustness to Gas Sensor Drift

CS 6140 Machine Learning — Course Project Report

All numbers below come from one **full-mode** run (not `--quick`) on the real UCI Gas Sensor Array Drift dataset (ID 224). Raw files are in `outputs/`, and figures are in `outputs/figures/`.

---

## 1. Objective

Chemical gas sensors drift over time. A classifier trained on early measurements may fail on later ones. This project asks three questions:

1. How much do standard classifiers lose when tested on **future** batches instead of a **random** split?
2. Which model (RBF SVM, Random Forest or a two-hidden-layer MLP) holds up best over time?
3. Does retraining with a small labeled sample from a newer batch help? We call this "limited recalibration".

## 2. Data

- **Source:** A. Vergara, Gas Sensor Array Drift Dataset, UCI ML Repository (ID 224). Archive SHA-256 `91e8f466…351fe4`.
- **Size:** 13,910 measurements, 128 features (16 sensors × 8 features each), 6 gases, 10 chronological batches over 36 months.
- **Labels:** ethanol, ethylene, ammonia, acetaldehyde, acetone and toluene, mapped to 0–5. Batch ID is never used as a model input.

**Table 1. Class counts by batch** (`class_distribution.csv`)

| Batch | Ethanol | Ethylene | Ammonia | Acetaldehyde | Acetone | Toluene | Total |
|---|---|---|---|---|---|---|---|
| 1 | 90 | 98 | 83 | 30 | 70 | 74 | 445 |
| 2 | 164 | 334 | 100 | 109 | 532 | 5 | 1,244 |
| 3 | 365 | 490 | 216 | 240 | 275 | 0 | 1,586 |
| 4 | 64 | 43 | 12 | 30 | 12 | 0 | 161 |
| 5 | 28 | 40 | 20 | 46 | 63 | 0 | 197 |
| 6 | 514 | 574 | 110 | 29 | 606 | 467 | 2,300 |
| 7 | 649 | 662 | 360 | 744 | 630 | 568 | 3,613 |
| 8 | 30 | 30 | 40 | 33 | 143 | 18 | 294 |
| 9 | 61 | 55 | 100 | 75 | 78 | 101 | 470 |
| 10 | 600 | 600 | 600 | 600 | 600 | 600 | 3,600 |

![Class distribution](outputs/figures/01_class_distribution.png)

The classes are very unbalanced across batches:
- Batches 3–5 contain no toluene, and batch 2 has only 5.
- Batch 8 is mostly acetone (143 of 294).
- Batch 10 is perfectly balanced, with 600 per class.
- Batch 10 makes up 82.5% of the pooled future test set (3,600 of 4,364). So pooled future scores mostly reflect batch 10.

## 3. Methods

### 3.1 Evaluation protocols

- **Chronological (deployment-like).**
  - Validation folds: train on batches 1–5 and validate on 6; train on 1–6 and validate on 7.
  - Hyperparameters are chosen by mean validation macro F1 across the two folds.
  - The final model is refit on batches 1–7 (9,546 samples) and tested once on batches 8–10 (4,364 samples). Each test batch is also scored separately.
- **Random (conventional comparator).**
  - Stratified 70/30 split: 9,737 training and 4,173 test samples.
  - Hyperparameters are chosen independently by 3-fold stratified CV on the training part.
  - Training and test sets mix the same time periods, so this protocol does not simulate deployment.
  - The two protocols differ in training size and test composition. Their gap is therefore not a pure causal estimate of drift.

### 3.2 Models and hyperparameter search

Each model had 6 candidate settings. The table shows the settings each protocol selected.

| Model | Preprocessing | Search space | Chronological selection | Random selection |
|---|---|---|---|---|
| RBF SVM | train-only standardization | C ∈ {1, 10, 100}, γ ∈ {scale, 0.01} | C=10, γ=0.01 | C=100, γ=scale |
| Random Forest | raw features | 6 settings of (trees, max depth, min leaf size) | 250 trees, no depth limit, min leaf 1 | same |
| MLP (PyTorch) | train-only standardization | 6 settings of (width, dropout, lr, weight decay, epochs) | width 256, dropout 0.2, lr 1e-3, wd 1e-4, 40 epochs | width 128, dropout 0.2, lr 1e-3, wd 1e-4, 50 epochs |

MLP details:
- Two hidden layers (width, then width/2) with ReLU and dropout.
- AdamW optimizer, cross-entropy loss, batch size 128.
- Final training loss fell from 0.636 to 0.013 on the chronological refit.

Safeguards:
- No PCA in any model.
- No hyperparameter or budget choice ever looks at test data.

### 3.3 Limited recalibration

- Each model keeps its chronologically selected hyperparameters.
- It is retrained from scratch on batches 1–7 plus a class-stratified random sample of batch 8:
  - 10% (29 samples)
  - 25% (74 samples)
  - 50% (147 samples)
- There are 3 sampling repeats. Within a repeat, the smaller samples are subsets of the larger ones, and all models get the same samples.
- The training seed is fixed, so the spread across repeats reflects which samples were chosen.
- All updated models, and the unchanged baseline, are scored on the same untouched batches 9–10 (4,070 samples).

### 3.4 Metrics

- Accuracy, macro F1 and balanced accuracy, plus per-class recall and confusion matrices.
- Macro metrics average only the classes present in the subset being scored. All six classes are present in batches 8, 9 and 10.

### 3.5 Run configuration

- Seed 42 and 3 recalibration repeats.
- CPU, Python 3.12.13, scikit-learn 1.10.0, PyTorch 2.15.0, NumPy 2.5.5, pandas 2.3.3, on macOS arm64.
- `--jobs 8`. This sets only the Random Forest's thread count, which does not change results when `random_state` is fixed.

## 4. Results

### 4.1 Random split vs. chronological evaluation

**Table 2. Overall test performance** (`summary.txt`, `metrics.csv`)

| Model | Protocol | n | Accuracy | Macro F1 | Balanced acc. |
|---|---|---|---|---|---|
| SVM | Random | 4,173 | 0.9938 | 0.9938 | 0.9930 |
| SVM | Chronological (b8–10) | 4,364 | 0.7218 | **0.7295** | 0.7267 |
| Random Forest | Random | 4,173 | 0.9954 | 0.9954 | 0.9951 |
| Random Forest | Chronological (b8–10) | 4,364 | 0.6201 | 0.6135 | 0.6144 |
| MLP | Random | 4,173 | 0.9938 | 0.9933 | 0.9930 |
| MLP | Chronological (b8–10) | 4,364 | 0.7195 | 0.7218 | 0.7178 |

![Protocol comparison, macro F1](outputs/figures/02_protocol_macro_f1.png)

What the table shows:
- **Random split:** all three models score about 0.99 macro F1 and are practically tied.
- **Chronological test:** macro F1 drops by 26.4 points (SVM), 27.2 points (MLP) and 38.2 points (Random Forest).
- The random split therefore greatly overstates how well these models would do in deployment.
- Under drift, the models no longer tie:
  - SVM is best (0.730).
  - The MLP is close behind (0.722), even though it is the most complex model.
  - Random Forest is clearly worst (0.614), although it was best on the random split.

### 4.2 Performance over time

**Table 3. Chronological models, macro F1 (accuracy) per future batch**

| Model | Batch 8 (n=294) | Batch 9 (n=470) | Batch 10 (n=3,600) |
|---|---|---|---|
| SVM | 0.900 (0.915) | 0.741 (0.764) | 0.700 (0.701) |
| Random Forest | 0.724 (0.861) | 0.734 (0.766) | 0.582 (0.581) |
| MLP | **0.930** (0.935) | **0.754** (0.770) | 0.689 (0.695) |

![Temporal macro F1](outputs/figures/03_temporal_f1.png)

Batch-level findings:
- **Trend:** all models get worse further from the training period. Batch 10 (month 36) is the hardest.
- **Batch 8 vs. batch 10:**
  - The MLP is best on batch 8, but SVM is best on batch 10.
  - SVM wins the pooled score because batch 10 dominates the pooled test set.
- **Batch 8, Random Forest:** accuracy (0.861) is far above macro F1 (0.724). Batch 8 is mostly acetone, which RF classifies well (recall 0.993). Its toluene recall there is only 0.111.
- **Batch 9, toluene:** every model essentially fails on toluene.
  - Recall: SVM 0/101, RF 0/101, MLP 1/101.
  - SVM and the MLP label almost all of it acetaldehyde (94 and 98 of 101).
  - RF splits it between ammonia (49) and acetaldehyde (41).
  - The other five classes in batch 9 are recognized almost perfectly, which is why balanced accuracy is about 0.81 there.

### 4.3 Per-class failures under drift

**Table 4. Per-class recall, chronological model on pooled batches 8–10**

| Model | Ethanol | Ethylene | Ammonia | Acetaldehyde | Acetone | Toluene |
|---|---|---|---|---|---|---|
| SVM | 0.803 | 0.818 | 0.868 | 0.561 | 0.523 | 0.789 |
| Random Forest | 0.495 | 0.631 | 0.624 | 0.671 | 0.836 | 0.430 |
| MLP | 0.676 | 0.823 | 0.882 | 0.367 | 0.744 | 0.814 |

On the random split, every per-class recall is at least 0.980.

Each model fails on different classes. Main batch-10 confusions (each class has 600 samples):
- **SVM:** acetone is predicted as ethanol 315 times; it is correct only 217 times.
- **MLP:** acetaldehyde is predicted as toluene 376 times; it is correct only 154 times.
- **Random Forest:** errors are spread more evenly. Batch-10 recall is 0.42 for ethanol and 0.51 for toluene.

| | |
|---|---|
| ![SVM chronological CM](outputs/figures/05_cm_svm_chronological.png) | ![SVM random CM](outputs/figures/05_cm_svm_random.png) |
| ![MLP chronological CM](outputs/figures/05_cm_dnn_chronological.png) | ![RF chronological CM](outputs/figures/05_cm_random_forest_chronological.png) |

### 4.4 Limited recalibration with batch-8 labels

**Table 5. Change in macro F1 on batches 9–10 vs. unchanged baseline** (mean ± SD over 3 sampling repeats; `adaptation.csv`)

| Model | Baseline F1 | +29 samples (10%) | +74 samples (25%) | +147 samples (50%) |
|---|---|---|---|---|
| SVM | 0.7111 | +0.0079 ± 0.0051 | +0.0129 ± 0.0022 | +0.0135 ± 0.0024 |
| Random Forest | 0.6017 | +0.0087 ± 0.0066 | +0.0179 ± 0.0095 | +0.0219 ± 0.0090 |
| MLP | 0.7069 | −0.0016 ± 0.0080 | +0.0115 ± 0.0074 | +0.0004 ± 0.0232 |

![Recalibration](outputs/figures/04_recalibration.png)

**SVM and Random Forest:**
- Both improved in all 9 runs (3 budgets × 3 repeats).
- Gains increased with budget but levelled off:
  - SVM: from 0.79 to 1.35 points; the minimum gain in any run was +0.0047.
  - RF: from 0.87 to 2.19 points; the minimum gain in any run was +0.0019.

**MLP: unreliable.**
- 10% budget: mean change −0.16 points (range −1.08 to +0.33).
- 25% budget: improved in all 3 repeats (+1.15 points on average).
- 50% budget: the mean change is almost zero, with a wide range (−1.95 to +2.58).
- So, for the MLP, adding more recent labels did not reliably help. It also made results more sensitive to which samples were drawn.

**Overall:**
- Even the best gain (RF, +2.2 points) is tiny next to the 26–38 point drop caused by drift.
- After recalibration, RF reaches 0.624 on batches 9–10. That is still well below the *un-recalibrated* SVM (0.711).
- The SDs above measure sampling variability only. They do not measure test-set uncertainty.

### 4.5 Observed distribution shift

We measured how far each class's mean feature vector moved from batch 1, after standardizing features on batches 1–7. Figure 7 and `feature_drift.csv` show RMS standardized shift.

| Batch | Ethanol | Ethylene | Ammonia | Acetaldehyde | Acetone | Toluene |
|---|---|---|---|---|---|---|
| 2 | 0.59 | 0.45 | 0.46 | 1.13 | 0.99 | 0.29 |
| 4 | 1.95 | 0.95 | 0.65 | 1.60 | 1.42 | — |
| 7 | 0.82 | 0.77 | 0.81 | 1.46 | 1.67 | 0.79 |
| 8 | 0.95 | 0.88 | 0.82 | 1.49 | **2.01** | 0.87 |
| 9 | 0.92 | 0.94 | 0.84 | 1.46 | 1.92 | 0.90 |
| 10 | 0.50 | 0.45 | 0.49 | 1.49 | 1.66 | 0.75 |

![Feature shift](outputs/figures/07_feature_shift.png)
![PCA](outputs/figures/06_pca.png)

How the shift behaves:
- It is large, depends on the class, and does not grow steadily over time.
- Acetaldehyde and acetone move the most, and they stay far from batch 1 from batch 2 onward. These are also the two classes with the lowest SVM recall in Table 4.
- In batch 10, ethanol, ethylene and ammonia move back toward batch 1 (shift ≈ 0.5). Yet batch 10 is still the hardest batch to classify.
- So mean shift from batch 1 does not by itself predict difficulty. Changes in spread, class overlap and concentration distributions also matter.

PCA:
- The projection is fitted on batches 1–7 only. The first two components explain 47.7% and 19.9% of training variance.
- Batch 10 spreads into regions with no batch 7 data, especially at large negative PC1.

These numbers describe changes in the feature distributions. They are not a causal measure of physical sensor aging.

### 4.6 Hyperparameter sensitivity

![Hyperparameter CV](outputs/figures/09_hyperparameter_cv.png)

Chronological validation:
- **Range across the 6 candidates (mean macro F1):**
  - SVM: 0.725–0.757
  - Random Forest: 0.663–0.670
  - MLP: 0.682–0.785
- **Fold difficulty:** the fold validated on batch 6 was much harder than the one validated on batch 7. For example, SVM scored 0.59–0.64 vs. 0.86–0.88.
- **MLP choice rests on one fold:** the selected candidate scored 0.795 on the batch-6 fold, while every other candidate scored 0.64–0.66. On the batch-7 fold it was not the best (0.775 vs. 0.794 for another candidate).
- **Optimism:** each selected model's validation score was higher than its later test score:
  - SVM: 0.757 vs. 0.730
  - RF: 0.670 vs. 0.613
  - MLP: 0.785 vs. 0.722

Random-split validation:
- All candidates scored 0.97–0.99.
- So random CV hides both the effect of drift and the differences between hyperparameters.

## 5. Discussion

**Random splits are misleading here.** On this dataset, the usual random split gives about 99% macro F1 for all three models. Training on the past and testing on the future gives 61–73%. Random-split model selection would also pick the wrong model: Random Forest is best on the random split but worst over time.

**Simpler models were as robust as the neural network.** A standardized RBF SVM had the best pooled future macro F1. The MLP was best on the nearest future batch (8) but slightly worse on batch 10, so the more complex model did not win overall. Random Forest on raw features generalized worst. This fits the fact that axis-aligned splits on absolute sensor values break when those values shift. However, we did not test RF on standardized features, so this explanation is untested.

**A little retraining helps a little.** Adding up to 147 labeled batch-8 samples gave consistent but small gains for SVM and RF (≤2.2 points) and no reliable gain for the MLP. Two likely reasons:
- The added samples are a small share of a training set of over 9,500.
- Batch 8 is far in time from batch 10, so its labels may not represent batch 10 well.

**Limitations:**
- Each protocol gives a single test result. There are no confidence intervals over the test set.
- Pooled future scores are dominated by batch 10.
- The class mix differs strongly across batches.
- Batches are not evenly spaced in time.
- The hyperparameter grids are small (6 candidates per model).
- Chronological selection uses only two folds, one of which is driven by batch 6.
- Recalibration here means supervised retraining. It is not hardware recalibration or neural-network fine-tuning.
- Only one training seed was used.

## 6. Conclusion

- Sensor drift cuts macro F1 by 26–38 points compared with a random split, which reports about 0.99.
- Under chronological evaluation, the RBF SVM (0.730) and MLP (0.722) did best, and Random Forest did worst (0.614).
- Limited supervised recalibration with batch-8 labels gave at most about 2 points of improvement and did not close the drift gap.
- Drift-aware evaluation should be the default when assessing gas-sensor classifiers.

## 7. Reproducibility

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v          # 5 tests, all pass
.venv/bin/python run_experiments.py --archive PATH/TO/gas+sensor+array+drift+dataset.zip \
    --output outputs --device cpu --jobs 8
```

Settings are recorded in `outputs/run_metadata.json`. Every hyperparameter candidate and fold score is in `cv_results.csv`, and sample-level predictions are in `predictions.csv`.

## References

1. A. Vergara, *Gas Sensor Array Drift Dataset*, UCI Machine Learning Repository, 2012. https://doi.org/10.24432/C5RP6W
2. A. Vergara, S. Vembu, T. Ayhan, M. A. Ryan, M. L. Homer, R. Huerta, "Chemical gas sensor drift compensation using classifier ensembles," *Sensors and Actuators B: Chemical*, 166–167, 320–329, 2012. https://doi.org/10.1016/j.snb.2012.01.074
