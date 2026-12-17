import io, tempfile, unittest, zipfile
from pathlib import Path
import numpy as np
from data import unpack, load_data, BATCH_COUNTS
from models import build
from run_experiments import metrics, split_data, select_subset

class TestPipeline(unittest.TestCase):
    def test_archive(self):
        inner=io.BytesIO(); outer=io.BytesIO()
        with zipfile.ZipFile(inner,'w') as z: z.writestr('Dataset/batch1.dat','1 1:0.1 128:2.0\n'); z.writestr('../bad.txt','bad')
        with zipfile.ZipFile(outer,'w') as z: z.writestr('nested.zip',inner.getvalue())
        with tempfile.TemporaryDirectory() as t:
            unpack(outer.getvalue(),Path(t)); self.assertTrue((Path(t)/'batch1.dat').exists()); self.assertEqual(len(list(Path(t).iterdir())),1)
    def test_libsvm_loader(self):
        with tempfile.TemporaryDirectory() as t:
            for batch,n in enumerate(BATCH_COUNTS,1):
                (Path(t)/f'batch{batch}.dat').write_text(''.join(f'{i%6+1} 1:1.5 128:-2.0\n' for i in range(n)))
            x,y,b=load_data(t)
            self.assertEqual(x.shape,(13910,128)); self.assertEqual(y[0],0)
            self.assertEqual(x[0,127],-2.0); self.assertEqual(b[-1],10)
    def test_metrics(self):
        m=metrics(np.array([0,0,1,1]),np.array([0,1,1,1])); self.assertEqual(m['accuracy'],.75); self.assertEqual(m['balanced_accuracy'],.75); self.assertTrue(np.isnan(m['recall_Ammonia']))
    def test_splits(self):
        batch=np.repeat(np.arange(1,11),60); y=np.tile(np.repeat(np.arange(6),10),10)
        tr,te,cv,rt,re,rcv=split_data(y,batch,42)
        self.assertEqual(batch[tr].max(),7); self.assertEqual(batch[te].min(),8)
        for a,b in cv: self.assertLess(batch[a].max(),batch[b].min())
        b8=np.flatnonzero(batch==8); a=select_subset(b8,y,.1,142); b=select_subset(b8,y,.5,142); self.assertTrue(set(a)<=set(b)); self.assertEqual(len(a),6)
    def test_training_scaler(self):
        rng=np.random.default_rng(42); x=rng.normal(size=(60,128)); y=np.repeat(np.arange(6),10); model=build('SVM',dict(C=1,gamma='scale'),42,1,'cpu').fit(x,y); np.testing.assert_allclose(model[0].mean_,x.mean(0)); self.assertEqual(model.predict(x[:3]).shape,(3,))
if __name__=='__main__': unittest.main()
