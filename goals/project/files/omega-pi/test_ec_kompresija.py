import numpy as np
rng=np.random.default_rng(20261214)
# True rule uses 3 of 12 features. Pure EC fits all; EC+compression penalizes weights.
def run(lam, n_train=120):
    true=np.zeros(12); true[:3]=[1.5,-1.2,1.0]
    X=rng.normal(0,1,(n_train,12)); y=(X@true+rng.normal(0,0.7,n_train)>0).astype(float)
    w=np.zeros(12)
    for _ in range(300):
        p=1/(1+np.exp(-X@w)); grad=X.T@(p-y)/n_train+lam*np.sign(w)
        w-=0.5*grad
    Xt=rng.normal(0,1,(2000,12)); yt=(Xt@true+rng.normal(0,0.7,2000)>0).astype(float)
    acc=np.mean(((Xt@w)>0)==(yt>0.5))
    complexity=np.sum(np.abs(w)>0.05)
    return acc, complexity, np.linalg.norm(w)
for name,lam in [('cisti EC',0.0),('EC+kompresija',0.02),('jaka kompresija',0.08)]:
    res=np.array([run(lam) for _ in range(40)])
    print(name,'transfer acc %.3f aktivnih %.1f norma %.2f'%tuple(res.mean(0)))
