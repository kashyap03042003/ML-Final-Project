# Evaluating Machine Learning Robustness to Gas Sensor Drift

CS 6140 Machine Learning course project. This repository implements the experiments in the proposal, not a claim of new state-of-the-art results.

## 1. Setup (Windows PowerShell)

Extract the ZIP, open its `sensor-drift` folder in VS Code, and open a terminal there. Python 3.10–3.12 is recommended.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using the virtual environment's Python directly avoids PowerShell activation-policy issues. On macOS/Linux, replace `py -3` with `python3` and `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## 2. Run

Full experiment (recommended for final report):

```powershell
.\.venv\Scripts\python.exe run_experiments.py --output outputs
```

The program downloads the original UCI dataset (ID 224), extracts ten batch files into `data/`, validates their sizes and labels, and runs the complete pipeline. It uses CPU by default if CUDA is unavailable. Use `--device cpu` to force CPU, or `--jobs 4` to set CPU parallelism.

If download fails, get the ZIP from https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset (Download button), then run:

```powershell
.\.venv\Scripts\python.exe run_experiments.py --archive "C:\Users\YOUR_NAME\Downloads\gas+sensor+array+drift+dataset.zip" --output outputs
```

Alternatively, extract `batch1.dat` through `batch10.dat` into `data/`. Do not use UCI dataset ID 270, which has a different label format.

For a fast initial real-data run with smaller candidate grids and fewer DNN epochs:

```powershell
.\.venv\Scripts\python.exe run_experiments.py --quick --repeats 1 --output outputs_quick
```

Quick-mode results are real if UCI data is used, but must be identified as reduced-search preliminary results. Full mode uses six candidates per model, two chronological validation folds, three random validation folds, and three recalibration repeats. It may be computationally expensive; use quick mode if necessary, and do not misstate its scope. Always use a new output directory for different runs. To test the pipeline without real data:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_experiments.py --synthetic --quick --repeats 1 --output outputs_smoke
```

Synthetic output is for software testing only, not report results.

## 3. Experimental protocol

- Data: 13,910 measurements, 128 numerical features, 16 chemical sensors, six gas labels, ten batches. Labels are mapped from 1–6 to 0–5 in the UCI order (ethanol, ethylene, ammonia, acetaldehyde, acetone, toluene). Batch ID is metadata, never a model input.
- Chronological CV: train 1–5 / validate 6; train 1–6 / validate 7. Select by equally weighted mean validation macro F1. Refit on batches 1–7 (9,546 observations). Evaluate once on batches 8–10 (4,364 observations), also separately on each batch.
- Random comparison: independently select hyperparameters on three stratified CV folds inside a 70/30 stratified split. Random evaluation mixes the same time periods across training and testing; it is a conventional comparator, not a deployment simulation. The two protocols have similar but not identical training sample sizes and differently composed test populations, so their score difference is not a pure causal estimate of drift.
- Models: RBF SVM, random forest, two-hidden-layer PyTorch MLP with ReLU/dropout, AdamW, and multiclass cross-entropy. The SVM and DNN use train-only standardization. RF uses raw numerical features because tree split decisions do not require scaling. No test-set tuning, no target leakage, no PCA in model training.
- Limited recalibration: retain the chronological model's selected hyperparameters and retrain each model from scratch with batches 1–7 plus a randomly selected 10%, 25%, or 50% of batch 8, stratified by available class (at least one example per present class, so realized counts may differ slightly from target). Three sampling seeds by default; subsets are nested within each repeat, shared across models. Training seed fixed to isolate sample selection variability. Evaluate all updated models and the original baseline on exactly the same untouched batches 9–10. No test-driven budget selection. This is supervised retraining, not sensor hardware recalibration or DNN fine-tuning.
- Accuracy, macro F1 and balanced accuracy; per-class recall and confusion matrices. Macro metrics average only classes with true support in each evaluated subset. Missing class recall is NaN. Thus batch-level macro metrics can involve different class sets; consult class distribution. Pooled future test is sample-weighted, dominated by large batch 10. The reported recalibration SD measures sampling variability, not independent test-set uncertainty.
- Drift analysis: train-only standardization and two-dimensional PCA for visualization; class-conditional RMS shift of feature means relative to batch 1. This measures observed feature-distribution shift, not a causal estimate of physical sensor aging (concentration distributions can also differ). Batch order is not equal time spacing; month 36 corresponds to batch 10.

## 4. Results and report

The `outputs/` folder includes:

| File | Purpose |
| --- | --- |
| `summary.txt` | Overall test results and recalibration changes |
| `metrics.csv` | Overall, per-batch and recalibration test scores |
| `cv_results.csv` | Every hyperparameter candidate and validation fold |
| `selected_params.csv` | Best candidate per model/protocol |
| `adaptation.csv` | Paired recalibration results by budget and repeat |
| `predictions.csv` | Sample-level predictions, with protocol and scope |
| `class_distribution.csv` | Actual gas counts by batch |
| `splits.csv` | Reproducible train/test membership |
| `training_history.csv` | DNN final training losses |
| `feature_drift.csv`, `pca.csv` | Descriptive distribution shift |
| `run_metadata.json` | Seeds, modes, versions and sample counts |
| `models/` | Final chronological models and DNN scaler/weights |
| `figures/` | PNG plots for the report |

Start the report with the class distribution figure, then the overall performance table, temporal macro F1 curve, recalibration curve, and selected confusion matrices. Use the hyperparameter CV figure to discuss model sensitivity. Explain the actual results, including negative recalibration outcomes if any. Never invent metrics or conclude that the most complex classifier must win.

## 5. Source structure

- `data.py`: download, extraction, label mapping, validation.
- `models.py`: model definitions, candidate grids, PyTorch training.
- `run_experiments.py`: split logic, model selection, experiments, metrics, CSV exports.
- `plots.py`: reproducible figures.
- `tests/test_pipeline.py`: archive safety, metrics, temporal split and scaler tests.

## References

1. A. Vergara, Gas Sensor Array Drift Dataset, UCI Machine Learning Repository, 2012. https://doi.org/10.24432/C5RP6W
2. A. Vergara et al., Chemical gas sensor drift compensation using classifier ensembles, Sensors and Actuators B: Chemical, 166–167, 320–329, 2012. https://doi.org/10.1016/j.snb.2012.01.074

## Verification status

Unit tests and a complete quick-mode synthetic smoke test passed in a CPU environment. The real UCI archive could not be downloaded in that environment due to network restrictions; actual-data training and performance have not been verified. No synthetic results are shipped as research output.
