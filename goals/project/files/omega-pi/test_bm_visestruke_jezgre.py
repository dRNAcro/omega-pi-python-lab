import numpy as np
rng=np.random.default_rng(31)
def run_trial():
    n=36; tasks=3
    # each task rule uses overlapping random subsets (no designated bridges)
    Wtrue=[]
    for k in range(tasks):
        w=np.zeros(n); idx=rng.choice(n,12,replace=False); w[idx]=rng.normal(0,1,12); Wtrue.append(w)
    theta=np.zeros((tasks,n))
    for t in range(2500):
        k=rng.integers(tasks); x=rng.normal(0,1,n); y=np.sign(x@Wtrue[k])
        theta[k]+=0.04*(y-np.tanh(x@theta[k]))*x
    def kappas(remove=None):
        out=[]
        for k in range(tasks):
            th=theta[k].copy()
            if remove is not None: th[remove]=0
            acc=[]
            for t in range(400):
                x=rng.normal(0,1,n); y=np.sign(x@Wtrue[k])
                acc.append((np.sign(x@th) if x@th!=0 else 1)==y)
            out.append(float(np.mean(acc)))
        return np.array(out)
    base=kappas(); BM=[]; Nphi=[]
    for v in range(n):
        d=base-kappas(remove=v)
        nphi=int(np.sum(d>0.02)); Nphi.append(nphi)
        BM.append(nphi*np.sum(np.maximum(d,0)))
    return np.array(BM),np.array(Nphi),base
BMs=[]; Ns=[]
for trial in range(10):
    BM,Nphi,base=run_trial(); BMs.append(BM); Ns.append(Nphi)
BM=np.concatenate(BMs); N=np.concatenate(Ns)
print("BM medijan",round(float(np.median(BM)),4),"90%",round(float(np.quantile(BM,0.9)),4),
      "max",round(float(BM.max()),4))
print("max/medijan",round(float(BM.max()/max(np.median(BM),1e-9)),2))
print("udio Nphi>=2",round(float(np.mean(N>=2)),3),"Nphi=3",round(float(np.mean(N==3)),3),
      "Nphi=0",round(float(np.mean(N==0)),3))
