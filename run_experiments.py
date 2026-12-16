"""Run all proposal experiments. No test-set hyperparameter selection."""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, torch, joblib
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from data import load_data, NAMES, FEATURES
from models import GRIDS, build
from plots import make_plots

LABELS=np.arange(6)

def metrics(y,p):
    # Some chronological batches lack particular classes. Macro metrics average
    # only classes actually present; absent classes have undefined recall.
    cm=confusion_matrix(y,p,labels=LABELS); support=cm.sum(1); present=support>0
    recall=np.divide(cm.diagonal(),support,out=np.full(6,np.nan),where=present)
    return dict(n=len(y),classes_present=int(present.sum()),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=LABELS[present],average='macro',zero_division=0),balanced_accuracy=float(np.nanmean(recall)),**{f'recall_{name}':v for name,v in zip(NAMES,recall)})

def split_data(y,batch,seed):
    ids=np.arange(len(y)); early=ids[batch<=7]; future=ids[batch>=8]
    chrono=[(ids[batch<=5],ids[batch==6]),(ids[batch<=6],ids[batch==7])]
    rtrain,rtest=train_test_split(ids,test_size=.30,stratify=y,random_state=seed)
    random_cv=[(rtrain[a],rtrain[b]) for a,b in StratifiedKFold(3,shuffle=True,random_state=seed).split(rtrain,y[rtrain])]
    for tr,va in chrono+random_cv:
        assert not np.intersect1d(tr,va).size and len(np.unique(y[tr]))==6
    assert not np.intersect1d(early,future).size and not np.intersect1d(rtrain,rtest).size
    return early,future,chrono,rtrain,rtest,random_cv

def select_subset(ids,y,fraction,seed):
    rng=np.random.default_rng(seed); parts=[]
    for label in np.unique(y[ids]):
        group=ids[y[ids]==label]; n=max(1,int(round(len(group)*fraction)))
        parts.append(rng.permutation(group)[:n])
    return np.sort(np.concatenate(parts))

def tune(name,X,y,folds,protocol,args,rows):
    grid=GRIDS[name][:2] if args.quick else GRIDS[name]
    if args.quick and name=='DNN': grid=[dict(p,epochs=8) for p in grid]
    best=None; best_score=-1
    for candidate,p in enumerate(grid):
        scores=[]
        for fold,(tr,va) in enumerate(folds,1):
            start=time.perf_counter(); model=build(name,p,args.seed,args.jobs,args.device).fit(X[tr],y[tr]); m=metrics(y[va],model.predict(X[va])); scores.append(m['macro_f1'])
            rows.append(dict(protocol=protocol,model=name,candidate=candidate,fold=fold,params=json.dumps(p,sort_keys=True),train_n=len(tr),seconds=time.perf_counter()-start,**m))
        score=float(np.mean(scores)); print(f'{protocol:13s} {name:13s} candidate {candidate+1}/{len(grid)}: CV macro F1={score:.4f}',flush=True)
        if score>best_score: best,best_score=p,score
    return best,best_score

def main(args):
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True); (out/'models').mkdir(exist_ok=True)
    torch.set_num_threads(max(1,min(args.jobs,4)))
    if args.device=='auto': args.device='cuda' if torch.cuda.is_available() else 'cpu'
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu')
    if args.synthetic:
        # Test fixture only, deliberately NOT a substitute for measured data.
        rng=np.random.default_rng(args.seed); batch=np.repeat(np.arange(1,11),72); y=np.tile(np.repeat(LABELS,12),10); centers=rng.normal(size=(6,128)); X=centers[y]+rng.normal(size=(len(y),128))+.08*batch[:,None]
    else: X,y,batch=load_data(args.data_dir,args.archive)
    dataset='SYNTHETIC TEST FIXTURE' if args.synthetic else 'UCI 224'
    print(f'{dataset}: {X.shape}, device={args.device}',flush=True)
    counts=pd.crosstab(pd.Series(batch,name='batch'),pd.Series(y,name='class')).reindex(index=range(1,11),columns=LABELS,fill_value=0); counts.columns=NAMES; counts.to_csv(out/'class_distribution.csv')
    early,future,chrono,rtrain,rtest,random_cv=split_data(y,batch,args.seed)
    b8=np.flatnonzero(batch==8); later=np.flatnonzero(batch>=9)
    split_manifest=pd.DataFrame(dict(sample_id=np.arange(len(y)),batch=batch,gas=[NAMES[i] for i in y],temporal=np.where(batch<=7,'train','test'),random='train')); split_manifest.loc[rtest,'random']='test'; split_manifest.to_csv(out/'splits.csv',index=False)
    cv,results,preds,chosen,adapt,history=[],[],[],[],[],[]
    def evaluate(model,name,protocol,ids,scope,repeat=0,fraction=0.,added=0,seconds=None,store=True):
        start=time.perf_counter(); p=model.predict(X[ids]); elapsed=time.perf_counter()-start
        row=dict(model=name,protocol=protocol,scope=scope,repeat=repeat,fraction=fraction,added_n=added,fit_seconds=seconds,predict_seconds=elapsed,**metrics(y[ids],p)); results.append(row)
        if store:
            preds.extend(dict(model=name,protocol=protocol,scope=scope,repeat=repeat,fraction=fraction,sample_id=int(i),batch=int(batch[i]),true=int(y[i]),pred=int(v)) for i,v in zip(ids,p))
        return row
    for name in GRIDS:
        best,score=tune(name,X,y,chrono,'chronological',args,cv); chosen.append(dict(model=name,protocol='chronological',params=json.dumps(best,sort_keys=True),cv_macro_f1=score))
        start=time.perf_counter(); model=build(name,best,args.seed,args.jobs,args.device).fit(X[early],y[early]); sec=time.perf_counter()-start
        stem=name.lower().replace(' ','_'); path=out/'models'/f'{stem}_chronological'
        if name=='DNN':
            model.save(path.with_suffix('.pt')); history.extend(dict(model=name,protocol='chronological',epoch=i+1,loss=v) for i,v in enumerate(model.history))
        else: joblib.dump(model,path.with_suffix('.joblib'))
        evaluate(model,name,'chronological',future,'all_future',seconds=sec)
        for b in [8,9,10]: evaluate(model,name,'chronological',np.flatnonzero(batch==b),f'batch_{b}')
        baseline=evaluate(model,name,'chronological',later,'batches_9_10')
        # The same frozen test set and the same selected hyperparameters for all budgets.
        for repeat in range(args.repeats):
            for fraction in [.10,.25,.50]:
                selected=select_subset(b8,y,fraction,args.seed+100+repeat)
                tr=np.concatenate([early,selected]); assert not np.intersect1d(tr,later).size
                start=time.perf_counter(); updated=build(name,best,args.seed,args.jobs,args.device).fit(X[tr],y[tr]); elapsed=time.perf_counter()-start
                row=evaluate(updated,name,'recalibrated',later,'batches_9_10',repeat,fraction,len(selected),elapsed)
                adapt.append(dict(model=name,repeat=repeat,fraction=fraction,added_n=len(selected),macro_f1=row['macro_f1'],baseline_macro_f1=baseline['macro_f1'],delta_macro_f1=row['macro_f1']-baseline['macro_f1'],accuracy=row['accuracy'],baseline_accuracy=baseline['accuracy']))
                print(f'adaptation {name} {fraction:.0%} repeat {repeat+1}: F1={row["macro_f1"]:.4f}',flush=True)
        best,score=tune(name,X,y,random_cv,'random',args,cv); chosen.append(dict(model=name,protocol='random',params=json.dumps(best,sort_keys=True),cv_macro_f1=score))
        start=time.perf_counter(); model=build(name,best,args.seed,args.jobs,args.device).fit(X[rtrain],y[rtrain]); sec=time.perf_counter()-start
        if name=='DNN': history.extend(dict(model=name,protocol='random',epoch=i+1,loss=v) for i,v in enumerate(model.history))
        evaluate(model,name,'random',rtest,'random_test',seconds=sec)
        # Persist completed models' metrics even if a later model fails.
        for filename,rows in [('cv_results',cv),('metrics',results),('predictions',preds),('selected_params',chosen),('adaptation',adapt),('training_history',history)]: pd.DataFrame(rows).to_csv(out/f'{filename}.csv',index=False)
    # Descriptive drift: train-only scaling and PCA, batch means in that space.
    scaler=StandardScaler().fit(X[early]); Z=scaler.transform(X); pca=PCA(n_components=2,random_state=args.seed).fit(Z[early]); coords=pca.transform(Z)
    pd.DataFrame(dict(pc1=coords[:,0],pc2=coords[:,1],batch=batch,gas=[NAMES[i] for i in y])).to_csv(out/'pca.csv',index=False)
    drift=[]
    for b in range(1,11):
        for c in LABELS:
            ref=Z[(batch==1)&(y==c)]; cur=Z[(batch==b)&(y==c)]
            if len(ref) and len(cur): drift.append(dict(batch=b,gas=NAMES[c],n=len(cur),mean_shift_rms=float(np.sqrt(np.mean((cur.mean(0)-ref.mean(0))**2)))))
    pd.DataFrame(drift).to_csv(out/'feature_drift.csv',index=False)
    meta=dict(dataset=dataset,quick=args.quick,seed=args.seed,repeats=args.repeats,device=args.device,n=len(y),features=X.shape[1],n_temporal_train=len(early),n_temporal_test=len(future),n_random_train=len(rtrain),n_random_test=len(rtest),pca_explained_variance=pca.explained_variance_ratio_.tolist(),python=sys.version,platform=platform.platform(),sklearn=sklearn.__version__,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__)
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    make_plots(out)
    m=pd.DataFrame(results); overall=m[m.scope.isin(['all_future','random_test'])][['model','protocol','n','accuracy','macro_f1','balanced_accuracy']]
    a=pd.DataFrame(adapt).groupby(['model','fraction']).agg(mean_delta_f1=('delta_macro_f1','mean'),sd_delta_f1=('delta_macro_f1','std'),added_n=('added_n','first')).reset_index()
    summary=f'{dataset}\nQuick run: {args.quick}\n\nOverall metrics\n{overall.to_string(index=False)}\n\nRecalibration (paired against unchanged baseline on batches 9–10)\n{a.to_string(index=False)}\n'
    (out/'summary.txt').write_text(summary,encoding='utf-8'); print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data-dir',default='data'); p.add_argument('--archive'); p.add_argument('--output',default='outputs'); p.add_argument('--seed',type=int,default=42); p.add_argument('--jobs',type=int,default=4); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--repeats',type=int,default=3); p.add_argument('--quick',action='store_true'); p.add_argument('--synthetic',action='store_true',help='Smoke-test fixture only, never report as real results.'); args=p.parse_args();
    if args.jobs<1 or args.repeats<1: p.error('--jobs and --repeats must be positive')
    if args.synthetic and args.output=='outputs': p.error('Synthetic run must use a separate --output directory')
    main(args)
