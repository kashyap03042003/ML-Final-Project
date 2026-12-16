"""Generate report-ready figures from saved experiment CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from data import NAMES
MODELS=['SVM','Random Forest','DNN']

def make_plots(out):
    out=Path(out); dest=out/'figures'; dest.mkdir(exist_ok=True)
    synthetic=json.loads((out/'run_metadata.json').read_text())['dataset'].startswith('SYNTHETIC')
    def save(fig,name):
        if synthetic: fig.text(.5,.005,'SYNTHETIC TEST FIXTURE — NOT REAL RESULTS',ha='center',fontsize=9,color='red')
        fig.tight_layout(rect=(0,.025 if synthetic else 0,1,1)); fig.savefig(dest/f'{name}.png',dpi=200,bbox_inches='tight'); plt.close(fig)
    m=pd.read_csv(out/'metrics.csv'); p=pd.read_csv(out/'predictions.csv'); a=pd.read_csv(out/'adaptation.csv')
    counts=pd.read_csv(out/'class_distribution.csv',index_col=0)
    fig,ax=plt.subplots(figsize=(9,4.8)); counts.plot.bar(stacked=True,ax=ax); ax.set(xlabel='Chronological batch',ylabel='Samples',title='Gas class distribution by batch'); ax.legend(ncol=3,fontsize=8); save(fig,'01_class_distribution')
    for metric in ['accuracy','macro_f1','balanced_accuracy']:
        t=m[m.scope.isin(['all_future','random_test'])].pivot(index='model',columns='protocol',values=metric).reindex(MODELS)
        fig,ax=plt.subplots(figsize=(7.5,4.5)); t.plot.bar(ax=ax,rot=0); ax.set(ylim=(0,1.05),ylabel=metric.replace('_',' ').title(),xlabel='',title='Random vs chronological evaluation'); ax.legend(title='Protocol'); save(fig,f'02_protocol_{metric}')
    fig,ax=plt.subplots(figsize=(7.5,4.5)); sub=m[(m.protocol=='chronological')&m.scope.isin(['batch_8','batch_9','batch_10'])]
    for name in MODELS:
        s=sub[sub.model==name]; ax.plot([8,9,10],s.macro_f1,marker='o',label=name)
    ax.set(xticks=[8,9,10],ylim=(0,1.05),xlabel='Held-out batch',ylabel='Macro F1 (present classes)',title='Temporal generalization'); ax.legend(); save(fig,'03_temporal_f1')
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for name in MODELS:
        g=a[a.model==name].groupby('added_n').delta_macro_f1.agg(['mean','std']); ax.errorbar(g.index,g['mean'],yerr=g['std'].fillna(0),marker='o',capsize=3,label=name)
    ax.axhline(0,color='gray',linestyle='--'); ax.set(xlabel='Labeled batch-8 samples added',ylabel='Change in macro F1',title='Limited recalibration on batches 9–10 (mean ± SD)'); ax.legend(); save(fig,'04_recalibration')
    for name in MODELS:
        for protocol,scope in [('chronological','all_future'),('random','random_test')]:
            s=p[(p.model==name)&(p.protocol==protocol)&(p.scope==scope)]
            cm=confusion_matrix(s.true,s.pred,labels=np.arange(6)); denom=cm.sum(1,keepdims=True); norm=np.divide(cm,denom,out=np.zeros_like(cm,dtype=float),where=denom!=0)
            fig,ax=plt.subplots(figsize=(7,5.5)); im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues'); fig.colorbar(im,ax=ax,label='Row fraction'); ax.set(xticks=range(6),yticks=range(6),xticklabels=NAMES,yticklabels=NAMES,xlabel='Predicted',ylabel='Actual',title=f'{name}: {protocol} confusion matrix'); plt.setp(ax.get_xticklabels(),rotation=40,ha='right')
            for i in range(6):
                for j in range(6): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if norm[i,j]>.55 else 'black',fontsize=8)
            save(fig,f'05_cm_{name.lower().replace(" ","_")}_{protocol}')
    coords=pd.read_csv(out/'pca.csv'); fig,ax=plt.subplots(figsize=(8,5))
    for b in [1,7,8,9,10]:
        s=coords[coords.batch==b]; ax.scatter(s.pc1,s.pc2,s=7,alpha=.30,label=f'Batch {b}')
    ax.set(xlabel='PC1',ylabel='PC2',title='PCA projection (fitted on batches 1–7)'); ax.legend(markerscale=2); save(fig,'06_pca')
    drift=pd.read_csv(out/'feature_drift.csv'); fig,ax=plt.subplots(figsize=(8,4.5))
    for gas,s in drift.groupby('gas'): ax.plot(s.batch,s.mean_shift_rms,marker='o',label=gas)
    ax.set(xticks=range(1,11),xlabel='Batch',ylabel='RMS standardized mean shift',title='Class-conditional feature shift relative to batch 1'); ax.legend(ncol=2,fontsize=8); save(fig,'07_feature_shift')
    history=pd.read_csv(out/'training_history.csv'); fig,ax=plt.subplots(figsize=(7,4))
    for protocol,s in history.groupby('protocol'): ax.plot(s.epoch,s.loss,label=protocol)
    ax.set(xlabel='Epoch',ylabel='Training cross-entropy',title='DNN training loss'); ax.legend(); save(fig,'08_dnn_loss')
    cv=pd.read_csv(out/'cv_results.csv'); fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,protocol in zip(axes,['chronological','random']):
        for name in MODELS:
            g=cv[(cv.protocol==protocol)&(cv.model==name)].groupby('candidate').macro_f1.agg(['mean','std']); ax.errorbar(g.index+1,g['mean'],yerr=g['std'].fillna(0),marker='o',capsize=2,label=name)
        ax.set(xlabel='Candidate ID (see cv_results.csv)',title=protocol.title(),ylim=(0,1.05)); ax.legend(fontsize=8)
    axes[0].set_ylabel('Validation macro F1 (mean ± SD)'); save(fig,'09_hyperparameter_cv')
