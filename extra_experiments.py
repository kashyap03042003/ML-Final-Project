"""Follow-up analyses for the chronological protocol (run after run_experiments.py).

1. Bootstrap 95% confidence intervals for the future-test scores (from saved predictions),
   including a paired SVM-minus-DNN comparison.
2. Training-seed variability of the final chronological RF and DNN models.
3. Per-batch normalization: an unsupervised drift correction in which every batch is
   standardized with its own feature statistics (no labels used). Hyperparameters are
   re-selected with the same chronological folds; the test batches are never used for tuning.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from data import load_data, NAMES
from models import GRIDS, build
from run_experiments import metrics

LABELS = np.arange(6)


def macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float); support = cm.sum(1); pred = cm.sum(0)
    present = support > 0
    prec = np.divide(tp, pred, out=np.zeros(6), where=pred > 0)
    rec = np.divide(tp, support, out=np.zeros(6), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(6), where=(prec + rec) > 0)
    return f1[present].mean()


def scores(y, p):
    cm = np.zeros((6, 6), dtype=int); np.add.at(cm, (y, p), 1)
    return (y == p).mean(), macro_f1_from_cm(cm)


def bootstrap(out, n_boot, seed):
    p = pd.read_csv(out / 'predictions.csv')
    rng = np.random.default_rng(seed); rows = []
    for protocol, scope in [('chronological', 'all_future'), ('random', 'random_test')]:
        sub = p[(p.protocol == protocol) & (p.scope == scope)]
        models = ['SVM', 'Random Forest', 'DNN']
        data = {m: sub[sub.model == m].sort_values('sample_id') for m in models}
        n = len(data['SVM']); idx = rng.integers(0, n, size=(n_boot, n))
        boot = {}
        for m in models:
            y, yp = data[m].true.to_numpy(), data[m].pred.to_numpy()
            acc, f1 = scores(y, yp)
            b = np.array([scores(y[i], yp[i]) for i in idx]); boot[m] = b
            rows.append(dict(protocol=protocol, comparison=m, accuracy=acc, acc_lo=np.percentile(b[:, 0], 2.5), acc_hi=np.percentile(b[:, 0], 97.5),
                             macro_f1=f1, f1_lo=np.percentile(b[:, 1], 2.5), f1_hi=np.percentile(b[:, 1], 97.5)))
        if protocol == 'chronological':
            assert (data['SVM'].sample_id.to_numpy() == data['DNN'].sample_id.to_numpy()).all()
            for a, c in [('SVM', 'DNN'), ('SVM', 'Random Forest'), ('DNN', 'Random Forest')]:
                d = boot[a] - boot[c]
                full = np.array(scores(data[a].true.to_numpy(), data[a].pred.to_numpy())) - np.array(scores(data[c].true.to_numpy(), data[c].pred.to_numpy()))
                rows.append(dict(protocol=protocol, comparison=f'{a} - {c}', accuracy=full[0], acc_lo=np.percentile(d[:, 0], 2.5), acc_hi=np.percentile(d[:, 0], 97.5),
                                 macro_f1=full[1], f1_lo=np.percentile(d[:, 1], 2.5), f1_hi=np.percentile(d[:, 1], 97.5)))
    return pd.DataFrame(rows)


def per_batch_standardize(X, batch):
    Z = np.empty_like(X)
    for b in np.unique(batch):
        m = batch == b; mu = X[m].mean(0); sd = X[m].std(0); sd[sd == 0] = 1.0
        Z[m] = (X[m] - mu) / sd
    return Z


def main(args):
    out = Path(args.output); dest = out / 'extra'; dest.mkdir(parents=True, exist_ok=True)
    X, y, batch = load_data(args.data_dir)
    early = np.flatnonzero(batch <= 7); future = np.flatnonzero(batch >= 8)
    folds = [(np.flatnonzero(batch <= 5), np.flatnonzero(batch == 6)), (np.flatnonzero(batch <= 6), np.flatnonzero(batch == 7))]
    selected = pd.read_csv(out / 'selected_params.csv')
    chosen = {r.model: json.loads(r.params) for r in selected[selected.protocol == 'chronological'].itertuples()}

    # 1. Bootstrap confidence intervals.
    ci = bootstrap(out, args.boot, args.seed); ci.to_csv(dest / 'bootstrap_ci.csv', index=False)
    print(ci.round(4).to_string(index=False), flush=True)

    # 2. Training-seed variability (original features, selected hyperparameters).
    seed_rows = []
    for name in ['Random Forest', 'DNN']:
        for s in args.seeds:
            model = build(name, chosen[name], s, args.jobs, 'cpu').fit(X[early], y[early])
            m = metrics(y[future], model.predict(X[future]))
            seed_rows.append(dict(model=name, features='original', seed=s, accuracy=m['accuracy'], macro_f1=m['macro_f1']))
            print(f'seed {name} {s}: acc={m["accuracy"]:.4f} F1={m["macro_f1"]:.4f}', flush=True)

    # 3. Per-batch normalization with chronological re-tuning.
    Z = per_batch_standardize(X, batch); bn_rows, bn_cv = [], []
    for name in GRIDS:
        best, best_score = None, -1
        for c, p in enumerate(GRIDS[name]):
            fs = [metrics(y[va], build(name, p, args.seed, args.jobs, 'cpu').fit(Z[tr], y[tr]).predict(Z[va]))['macro_f1'] for tr, va in folds]
            bn_cv.append(dict(model=name, candidate=c, params=json.dumps(p, sort_keys=True), fold1=fs[0], fold2=fs[1], mean=np.mean(fs)))
            if np.mean(fs) > best_score: best, best_score = p, float(np.mean(fs))
        print(f'per-batch {name}: selected {best} (CV F1={best_score:.4f})', flush=True)
        seeds = [args.seed] if name == 'SVM' else args.seeds
        for s in seeds:
            model = build(name, best, s, args.jobs, 'cpu').fit(Z[early], y[early])
            for scope, ids in [('all_future', future)] + [(f'batch_{b}', np.flatnonzero(batch == b)) for b in (8, 9, 10)]:
                m = metrics(y[ids], model.predict(Z[ids]))
                bn_rows.append(dict(model=name, seed=s, scope=scope, params=json.dumps(best, sort_keys=True), cv_macro_f1=best_score, **m))
            if name != 'SVM':
                r = [x for x in bn_rows if x['model'] == name and x['seed'] == s and x['scope'] == 'all_future'][0]
                seed_rows.append(dict(model=name, features='per-batch normalized', seed=s, accuracy=r['accuracy'], macro_f1=r['macro_f1']))
    pd.DataFrame(seed_rows).to_csv(dest / 'seed_variability.csv', index=False)
    pd.DataFrame(bn_cv).to_csv(dest / 'batchnorm_cv.csv', index=False)
    bn = pd.DataFrame(bn_rows); bn.to_csv(dest / 'batchnorm_results.csv', index=False)

    # Summary.
    sv = pd.DataFrame(seed_rows).groupby(['model', 'features']).agg(acc_mean=('accuracy', 'mean'), acc_sd=('accuracy', 'std'), f1_mean=('macro_f1', 'mean'), f1_sd=('macro_f1', 'std'), f1_min=('macro_f1', 'min'), f1_max=('macro_f1', 'max'), n=('seed', 'size'))
    bs = bn.groupby(['model', 'scope']).agg(acc_mean=('accuracy', 'mean'), f1_mean=('macro_f1', 'mean'), f1_sd=('macro_f1', 'std'), n=('seed', 'size')).reset_index()
    summary = f'Bootstrap ({args.boot} resamples)\n{ci.round(4).to_string(index=False)}\n\nSeed variability\n{sv.round(4).to_string()}\n\nPer-batch normalization\n{bs.round(4).to_string(index=False)}\n'
    (dest / 'summary_extra.txt').write_text(summary, encoding='utf-8'); print(summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data'); p.add_argument('--output', default='outputs')
    p.add_argument('--seed', type=int, default=42); p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    p.add_argument('--boot', type=int, default=2000); p.add_argument('--jobs', type=int, default=4)
    main(p.parse_args())
