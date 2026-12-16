"""Three candidate classifiers. All transforms are fitted on training only."""
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

GRIDS = {
    'SVM': [dict(C=c,gamma=g) for c in [1,10,100] for g in ['scale',0.01]],
    'Random Forest': [dict(n_estimators=n,max_depth=d,min_samples_leaf=l) for n,d,l in [(150,None,1),(250,None,1),(150,16,1),(250,24,2),(150,12,3),(250,None,3)]],
    'DNN': [dict(width=w,dropout=d,lr=lr,weight_decay=wd,epochs=e) for w,d,lr,wd,e in [(64,.1,.001,1e-4,40),(128,.2,.001,1e-4,50),(128,.1,.0005,1e-4,50),(128,.3,.001,1e-3,50),(256,.2,.001,1e-4,40),(64,.3,.0005,1e-3,60)]]
}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def network(width, dropout):
    return nn.Sequential(nn.Linear(128,width),nn.ReLU(),nn.Dropout(dropout),nn.Linear(width,width//2),nn.ReLU(),nn.Dropout(dropout),nn.Linear(width//2,6))

class DNN:
    def __init__(self, params, seed, device):
        self.params=params; self.seed=seed; self.device=device
    def fit(self,X,y):
        seed_all(self.seed); self.scaler=StandardScaler().fit(X)
        x=torch.from_numpy(self.scaler.transform(X).astype('float32'))
        t=torch.from_numpy(y.astype('int64'))
        loader=DataLoader(TensorDataset(x,t),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(self.seed))
        p=self.params; self.net=network(p['width'],p['dropout']).to(self.device)
        opt=torch.optim.AdamW(self.net.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
        loss_fn=nn.CrossEntropyLoss(); self.history=[]
        for epoch in range(p['epochs']):
            self.net.train(); total=0.
            for xb,yb in loader:
                xb,yb=xb.to(self.device),yb.to(self.device); opt.zero_grad(set_to_none=True)
                loss=loss_fn(self.net(xb),yb); loss.backward(); opt.step(); total+=loss.item()*len(yb)
            self.history.append(total/len(y))
        return self
    def predict(self,X):
        self.net.eval()
        with torch.no_grad():
            x=torch.from_numpy(self.scaler.transform(X).astype('float32'))
            return np.concatenate([self.net(xb.to(self.device)).argmax(1).cpu().numpy() for xb in x.split(1024)])
    def save(self,path):
        torch.save({'params':self.params,'state_dict':{k:v.detach().cpu() for k,v in self.net.state_dict().items()},'mean':self.scaler.mean_.tolist(),'scale':self.scaler.scale_.tolist()},path)

def build(name,params,seed,jobs,device):
    if name=='SVM': return make_pipeline(StandardScaler(),SVC(kernel='rbf',**params,cache_size=512))
    if name=='Random Forest': return RandomForestClassifier(**params,random_state=seed,n_jobs=jobs)
    if name=='DNN': return DNN(params,seed,device)
    raise ValueError(name)
