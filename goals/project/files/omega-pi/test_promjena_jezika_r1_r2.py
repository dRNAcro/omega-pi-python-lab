import numpy as np
rng=np.random.default_rng(20261214)
# Hidden latent factor generates 12 observables; label depends on latent.
# R1: local rules on raw features. R2: one latent projection (PCA-like, unsupervised).
def run(n=150):
    load=rng.normal(0,1,12); load/=np.linalg.norm(load)
    def gen(m):
        z=rng.normal(0,1,m); X=np.outer(z,load)+rng.normal(0,0.8,(m,12))
        y=(z+rng.normal(0,0.5,m)>0).astype(float); return X,y,z
    X,y,_=gen(n); Xt,yt,_=gen(2000)
    # R1 logistic on raw
    w=np.zeros(12)
    for _ in range(400):
        p=1/(1+np.exp(-X@w)); w-=0.3*(X.T@(p-y)/n+0.01*np.sign(w))
    acc1=np.mean(((Xt@w)>0)==(yt>0.5)); desc1=np.sum(np.abs(w)>0.05)
    # R2 latent projection via top eigenvector of covariance
    C=np.cov(X.T); vals,vecs=np.linalg.eigh(C); v=vecs[:,-1]
    if np.corrcoef(X@v,y)[0,1]<0: v=-v
    s=X@v; st=Xt@v; a=0.0
    for _ in range(400):
        p=1/(1+np.exp(-a*s)); a-=0.3*np.mean((p-y)*s)
    acc2=np.mean(((a*st)>0)==(yt>0.5)); desc2=1
    return acc1,desc1,acc2,desc2
res=np.array([run() for _ in range(40)])
print('R1 lokalna pravila transfer %.3f opis %.1f'%(res[:,0].mean(),res[:,1].mean()))
print('R2 latentna simetrija transfer %.3f opis %.1f'%(res[:,2].mean(),res[:,3].mean()))
print('upsilon opis log %.2f delta transfer %.3f'%(np.log(res[:,1].mean()/res[:,3].mean()),res[:,2].mean()-res[:,0].mean()))
