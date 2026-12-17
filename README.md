# Evaluating Machine Learning Robustness to Gas Sensor Drift

**CS 6140 Machine Learning — Final Project, Fall 2026**
Prathmesh Bhosale and Krishna Kashyap Pasumarthi

Chemical gas sensors drift over time. A classifier trained on early readings can fail on later ones. This project measures how badly that happens. We compare three classifiers (RBF SVM, Random Forest and a PyTorch neural network) on the [UCI Gas Sensor Array Drift dataset](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset).

We evaluate them in two ways:
- **Random split:** mixes all time periods in training and testing.
- **Chronological split:** trains on batches 1–7 and tests on the later batches 8–10.

We also test whether retraining with a small number of newer labeled samples helps.

📄 **Full report:** [CS6140_Sensor_Drift_Final_Report.pdf](CS6140_Sensor_Drift_Final_Report.pdf)

---

## Key results

| Model | Random split accuracy | Chronological accuracy (batches 8–10) | Chronological macro F1 |
|---|---|---|---|
| SVM (RBF) | 99.38% | **72.18%** | **72.95%** |
| Random Forest | 99.54% | 62.01% | 61.35% |
| DNN (MLP) | 99.38% | 71.95% | 72.18% |

- **Random splits overstate real-world performance.** All models reach about 99% on a random split but lose 27–38 points on future batches.
- **The ranking changes under drift.** Random Forest is best on the random split but worst on future data. The SVM and DNN are comparably robust.
- **Retraining with a few newer labels helps only a little.** We added up to 147 labeled samples from batch 8:
  - Random Forest gained at most +2.2 macro F1 points and the SVM +1.4.
  - The DNN showed no consistent gain.
- **The SVM–DNN gap is not statistically significant.** The paired bootstrap 95% interval for their macro F1 difference is −0.37 to +1.89 points. Both beat Random Forest by more than 10 points.
- **A simple fix didn't work.** Per-batch normalization, an unsupervised drift correction, lowered macro F1 for every model. The SVM fell from 72.95% to 58.62%.

---

## Quick start

### Requirements

- Python 3.10–3.12. We used 3.12.
- About 1 GB of disk space for dependencies.
- No GPU needed. Everything runs on CPU.

### 1. Clone and set up

**macOS / Linux**

```bash
git clone https://github.com/kashyap03042003/ML-Final-Project.git
cd ML-Final-Project
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/kashyap03042003/ML-Final-Project.git
cd ML-Final-Project
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> The commands call the virtual environment's Python directly, so you don't need to activate it. This also avoids PowerShell execution-policy errors.

### 2. Run the tests (optional, a few seconds)

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### 3. Run the experiments

```bash
.venv/bin/python run_experiments.py --output outputs_rerun
```

On Windows, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

The script does the following:
1. Downloads the dataset from UCI and extracts the ten batch files into `data/`.
2. Checks every batch's sample count and labels.
3. Tunes and trains all three models under both protocols.
4. Runs the retraining experiment.
5. Writes all results and figures to the output folder.

The full run takes a few minutes on a modern laptop CPU.

> **Note:** the results used in our report are already in `outputs/`. Use a new folder name, such as `outputs_rerun`, so they aren't overwritten.

### 4. Run the follow-up analyses (about 2 minutes)

```bash
.venv/bin/python extra_experiments.py --output outputs_rerun
```

This script reads the results of step 3 from the given folder. It writes the following to `outputs_rerun/extra/`:
- bootstrap confidence intervals;
- training-seed variability for Random Forest and the DNN;
- the per-batch normalization experiment.

---

## Command-line options

| Option | Default | Description |
|---|---|---|
| `--output DIR` | `outputs` | Folder for results and figures |
| `--data-dir DIR` | `data` | Folder for the dataset files |
| `--archive PATH` | — | Use a ZIP you downloaded yourself instead of downloading |
| `--seed N` | `42` | Random seed for splits and training |
| `--repeats N` | `3` | Number of sampling repeats in the retraining experiment |
| `--jobs N` | `4` | CPU threads (Random Forest and PyTorch) |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `--quick` | off | Smaller hyperparameter search and fewer DNN epochs, for a fast check |
| `--synthetic` | off | Use generated test data instead of the real dataset. For testing the code only. |

Examples:

```bash
# Fast preliminary run (reduced search, results are not comparable to the full run)
.venv/bin/python run_experiments.py --quick --repeats 1 --output outputs_quick

# Check the code end-to-end without downloading anything
.venv/bin/python run_experiments.py --synthetic --quick --repeats 1 --output outputs_smoke
```

---

## Troubleshooting

**The automatic download fails.** Download the ZIP manually from the [UCI dataset page](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) using the **Download** button. Then point the script to it:

```bash
.venv/bin/python run_experiments.py --archive ~/Downloads/gas+sensor+array+drift+dataset.zip --output outputs_rerun
```

You can also extract `batch1.dat` to `batch10.dat` into `data/` yourself.

**Wrong dataset.** Use UCI dataset **224**. Dataset 270 (the "Gas Sensor Array Drift Dataset at Different Concentrations") stores labels in a different format, so the loader rejects it.

**CUDA errors.** Add `--device cpu`. The project doesn't need a GPU.

---

## Experimental design

- **Data**
  - 13,910 samples with 128 features each (16 sensors × 8 features).
  - 6 gases: ethanol, ethylene, ammonia, acetaldehyde, acetone and toluene.
  - 10 batches recorded over 36 months.
  - The batch number is used only to split the data, never as a model input.
- **Chronological protocol**
  - Hyperparameters are chosen on two time-ordered folds: train on 1–5 and validate on 6; train on 1–6 and validate on 7.
  - The final model is retrained on batches 1–7 (9,546 samples) and tested once on batches 8–10 (4,364 samples).
- **Random protocol**
  - A stratified 70/30 split, with hyperparameters chosen by 3-fold cross-validation on the training part.
- **Models**
  - RBF SVM and a two-hidden-layer MLP (ReLU, dropout, AdamW, cross-entropy). Both use standardization fitted on training data only.
  - Random Forest on raw features.
  - Each model has 6 hyperparameter candidates per protocol.
- **Retraining experiment**
  - Each model keeps its chronologically selected settings.
  - It is retrained on batches 1–7 plus 10%, 25% or 50% of batch 8 (29, 74 or 147 samples), repeated with 3 random samples.
  - All versions are tested on the same untouched batches 9–10.
- **Metrics**
  - Accuracy, macro F1, balanced accuracy, per-class recall and confusion matrices.
- **Uncertainty and drift correction**
  - Bootstrap 95% confidence intervals (2,000 resamples) and five training seeds.
  - Per-batch normalization, re-tuned on the same chronological folds.
- **Drift analysis**
  - PCA projection, and the shift of each gas's mean feature vector relative to batch 1.

No test data is used for tuning or model selection.

---

## Output files

Every run writes these files to the output folder:

| File | Contents |
|---|---|
| `summary.txt` | Overall results and retraining gains, in plain text |
| `metrics.csv` | All test scores: overall, per batch and per retraining run |
| `cv_results.csv` | Validation score of every hyperparameter candidate and fold |
| `selected_params.csv` | Chosen hyperparameters per model and protocol |
| `adaptation.csv` | Retraining results for each budget and repeat |
| `predictions.csv` | Prediction for every test sample |
| `class_distribution.csv` | Number of samples per gas in each batch |
| `splits.csv` | Train/test assignment of every sample |
| `training_history.csv` | DNN training loss per epoch |
| `feature_drift.csv`, `pca.csv` | Data for the drift analysis |
| `run_metadata.json` | Seed, sample counts and library versions |
| `models/` | Saved final chronological models |
| `figures/` | All plots used in the report (PNG) |
| `extra/` | Follow-up analyses from `extra_experiments.py`: `bootstrap_ci.csv`, `seed_variability.csv`, `batchnorm_results.csv`, `batchnorm_cv.csv`, `summary_extra.txt` |

---

## Project structure

```
ML-Final-Project/
├── run_experiments.py   # main script: splits, tuning, training, evaluation, CSV export
├── data.py              # dataset download, extraction and validation
├── models.py            # SVM, Random Forest and PyTorch DNN; hyperparameter grids
├── plots.py             # generates all figures
├── extra_experiments.py # bootstrap CIs, seed variability, per-batch normalization
├── tests/
│   └── test_pipeline.py # unit tests (archive handling, metrics, splits, scaling)
├── outputs/             # results and figures from our full run
├── CS6140_Sensor_Drift_Final_Report.pdf
├── requirements.txt
└── README.md
```

---

## Reproducibility

Our reported results come from one full run with seed 42. Its configuration:

| Setting | Value |
|---|---|
| Python | 3.12.13 |
| scikit-learn | 1.10.0 |
| PyTorch | 2.15.0 |
| NumPy | 2.5.5 |
| pandas | 2.3.3 |
| Hardware | CPU, macOS on Apple Silicon |

The exact settings are recorded in [`outputs/run_metadata.json`](outputs/run_metadata.json). Other library versions or hardware may change the last decimal places of the results, especially for the neural network.

---

## References

1. A. Vergara, *Gas Sensor Array Drift Dataset*, UCI Machine Learning Repository, 2012. https://doi.org/10.24432/C5RP6W
2. A. Vergara, S. Vembu, T. Ayhan, M. A. Ryan, M. L. Homer, and R. Huerta, "Chemical gas sensor drift compensation using classifier ensembles," *Sensors and Actuators B: Chemical*, 166–167, 320–329, 2012. https://doi.org/10.1016/j.snb.2012.01.074
