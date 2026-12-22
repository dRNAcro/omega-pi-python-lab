import numpy as np
rng=np.random.default_rng(20261214)
# Latent factor world. Grammars: raw R1, latent R2, random projections (noise grammars).
# A5 strength = how many candidate grammars tried and acceptance laxity.
def fit_eval(Z,y,Zt,yt,lam=0.02):
    w=np.zeros(Z.shape[1])
    for _ in range(300):
        p=1/(1+np.exp(-Z@w)); w-=0.3*(Z.T@(p-y)/len(y)+lam*np.sign(w))
    acc=np.mean(((Zt@w)>0)==(yt>0.5)); desc=np.sum(np.abs(w)>0.05)
    return acc,desc
def run(strength):
    load=rng.normal(0,1,12); load/=np.linalg.norm(load)
    def gen(m):
        z=rng.normal(0,1,m); X=np.outer(z,load)+rng.normal(0,0.8,(m,12))
        y=(z+rng.normal(0,0.5,m)>0).astype(float); return X,y
    X,y=gen(150); Xt,yt=gen(2000); Xv,yv=gen(300)
    grammars=[('R1',X,Xv,Xt)]
    if strength>0:
        C=np.cov(X.T); vals,vecs=np.linalg.eigh(C); v=vecs[:,-1]
        grammars.append(('R2',(X@v)[:,None],(Xv@v)[:,None],(Xt@v)[:,None]))
    n_noise={0:0,1:3,2:30}[strength]
    for i in range(n_noise):
        P=rng.normal(0,1,(12,6)); grammars.append((f'N{i}',X@P,Xv@P,Xt@P))
    best=None
    for name,Z,Zv,Zt in grammars:
        acc_v,desc=fit_eval(Z,y,Zv,yv)
        score=acc_v-0.01*desc
        if strength==2: score=acc_v  # strong A5 without A4 discipline
        if best is None or score>best[0]:
            acc_t,_=fit_eval(Z,y,Zt,yt); best=(score,name,acc_t,desc)
    return best[1].startswith('R2'),best[2],best[3]
for s,name in [(0,'A5=0'),(1,'A5 slabo'),(2,'A5 jako bez A4')]:
    res=np.array([run(s) for _ in range(40)],dtype=float)
    print(name,'udio R2 %.2f transfer %.3f opis %.1f'%(res[:,0].mean(),res[:,1].mean(),res[:,2].mean()))
