"""Download and parse the original UCI dataset (ID 224, not ID 270)."""
from pathlib import Path
from urllib.request import urlopen, Request
import io, zipfile, re, hashlib
import numpy as np
from sklearn.datasets import load_svmlight_file

URL = 'https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip'
NAMES = ['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene']
BATCH_COUNTS = [445,1244,1586,161,197,2300,3613,294,470,3600]
FEATURES = [f'sensor_{i:02d}_{f}' for i in range(1,17) for f in ('delta_R','normalized_delta_R','rise_001','rise_01','rise_1','decay_001','decay_01','decay_1')]

def unpack(blob, dest):
    """Extract only known batch files, including a nested archive if present."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if re.fullmatch(r'batch(?:[1-9]|10)\.dat', name, re.I):
                (dest/name.lower()).write_bytes(z.read(info))
            elif name.lower().endswith('.zip') and not name.startswith('.'):
                unpack(z.read(info), dest)

def prepare(root, archive=None):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    paths = [root/f'batch{i}.dat' for i in range(1,11)]
    if all(p.is_file() for p in paths): return paths
    # Accept manually extracted Dataset/batch*.dat too.
    for p in paths:
        if not p.exists():
            matches = list(root.rglob(p.name))
            if matches: p.write_bytes(matches[0].read_bytes())
    if all(p.is_file() for p in paths): return paths
    if archive:
        blob = Path(archive).read_bytes()
    else:
        try:
            with urlopen(Request(URL, headers={'User-Agent':'Mozilla/5.0'}), timeout=90) as r: blob = r.read()
        except Exception as e:
            raise RuntimeError(f'Cannot download UCI data. Download {URL} in a browser and rerun with --archive PATH_TO_ZIP.') from e
    print('Archive SHA256:', hashlib.sha256(blob).hexdigest(), flush=True)
    unpack(blob, root)
    if not all(p.is_file() for p in paths): raise ValueError('Archive did not contain all ten batch*.dat files.')
    return paths

def load_data(root, archive=None):
    xs,ys,bs = [],[],[]
    for b,p in enumerate(prepare(root,archive),1):
        x,y = load_svmlight_file(str(p), n_features=128, zero_based=False)
        if len(y)!=BATCH_COUNTS[b-1]: raise ValueError(f'Unexpected batch {b} size: {len(y)}')
        if not np.isin(y, np.arange(1,7)).all(): raise ValueError(f'Invalid gas label in batch {b}')
        xs.append(x.toarray()); ys.append(y.astype(int)-1); bs.append(np.full(len(y),b,dtype=int))
    X,y,batch = np.vstack(xs),np.concatenate(ys),np.concatenate(bs)
    if not np.isfinite(X).all(): raise ValueError('Non-finite feature values found.')
    if X.shape!=(13910,128) or set(y)!=set(range(6)): raise ValueError('Unexpected dataset shape or missing class')
    return X,y,batch
