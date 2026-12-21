"""Check the public benchmark against the archived probabilities, without retraining."""
from pathlib import Path
import csv
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from reject_option import decide,cost_matrix
from config import RESULTS as root, SEED,N_FOLDS

def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

def folds(y):
    # StratifiedKFold(shuffle=True), ordered by class first appearance.
    rng=np.random.RandomState(SEED)
    f=np.zeros(len(y),int)
    start=0
    for c in dict.fromkeys(y):
        n=int((y==c).sum())
        idx=np.sort(np.arange(start,start+n)%N_FOLDS)
        rng.shuffle(idx)
        f[y==c]=idx
        start+=n
    return f

def metrics(cm):
    d=cm.diagonal()
    def ratio(a,b):
        return np.divide(a,b,out=np.zeros_like(a,float),where=b!=0)
    return [d.sum()/cm.sum(),ratio(d,cm.sum(0)).mean(),ratio(d,cm.sum(1)).mean(),
            ratio(2*d,cm.sum(0)+cm.sum(1)).mean()]

def main():
    man=rows('manifest.csv')
    paths={r['path'] for r in man}
    excluded={r['path'] for r in rows('excluded.csv')}
    assert not paths & excluded and len(paths)==len(man)==10077
    assert paths|excluded=={r['path'] for r in rows('manifest_all.csv')}
    b=rows('benchmark.csv')
    assert len({(x['dataset'],x['method']) for x in b})==len(b)==42
    for row in b:
        ds=row['dataset']
        key=row['method'].replace(' ','_').replace('/','-')
        file=root/'oof'/f'{ds}__{key}.npz'
        with np.load(file,allow_pickle=False) as data:
            idx=data['idx']
            prob=data['proba']
        current=np.array([i for i,r in enumerate(man) if r["dataset"]==ds])
        assert np.array_equal(idx-idx[0],current-current[0])
        assert np.array_equal(idx,current)
        with np.load(file) as z:
            assert np.array_equal(z["y"],[man[i]["label"] for i in idx]) and np.array_equal(z["classes"],np.unique(z["y"]))
        y=np.array([man[i]['label'] for i in idx])
        labels,t=np.unique(y,return_inverse=True)
        assert prob.shape==(len(y),len(labels)) and np.allclose(prob.sum(1),1,atol=1e-4)
        assert np.isfinite(prob).all() and prob.min()>=0
        pred=prob.argmax(1)
        f=folds(y)
        cm=np.zeros((N_FOLDS,len(labels),len(labels)),int)
        np.add.at(cm,(f,t,pred),1)
        values=np.array([metrics(c) for c in cm])
        actual=np.r_[values.mean(0),values.std(0)[[0,3]]]
        expected=[float(row[k]) for k in ('acc','prec','rec','f1','acc_std','f1_std')]
        np.testing.assert_allclose(actual,expected,atol=1e-7,err_msg=str(file))
        if ds=='realwaste' and key=='Fusion_(3_CNNs)_+_SVM':
            print(labels,cm.sum(0),sep='\n')
            d=decide(prob,labels)
            for a in (pred,d,np.where(prob.max(1)>np.quantile(prob.max(1),(d<0).mean()),pred,-1)):
                print('review, wrong, severe:',(a<0).sum(),((a>=0)&(a!=t)).sum(),
                      ((a>=0)&(cost_matrix(labels)[t,a]>=3)).sum())
    print('PASS: 42 results, 5 folds each. No refit. Six-class demo excluded.')
if __name__=='__main__':
    main()
