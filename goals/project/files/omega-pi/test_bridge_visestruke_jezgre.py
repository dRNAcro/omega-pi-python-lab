import numpy as np
rng=np.random.default_rng(13)
def performance(W,mods):
    # future kappa: cross-core communication strength via resolvent
    n=len(W); sr=max(abs(np.linalg.eigvals(W))); Wn=W/sr*0.9
    R=np.linalg.inv(np.eye(n)-Wn)
    vals=[]
    for a in range(len(mods)):
        for b in range(len(mods)):
            if a!=b:
                vals.append(np.mean(np.abs(R[np.ix_(mods[b],mods[a])])))
    return float(np.mean(vals))
def gammas(W,r=0.05):
    n=len(W); out=[]; sr=max(abs(np.linalg.eigvals(W))); Wn=W/sr*0.92
    for i in range(n):
        x=np.zeros(n); x[i]=r; tot=0
        for t in range(50):
            x=np.tanh(Wn@x)*0.92; tot+=np.sum(np.abs(x))
        out.append(tot/r)
    return np.array(out)
Bs=[]; Gs=[]; ratios=[]
for trial in range(10):
    n=75; mods=[list(range(0,20)),list(range(20,40)),list(range(40,60))]
    W=rng.normal(0,0.22/np.sqrt(n),(n,n))
    for m in mods:
        for i in m:
            for j in m:
                if i!=j: W[i,j]+=rng.normal(0.09,0.02)
    # weak random inter-module links, no designated bridges
    for i in range(n):
        for j in range(n):
            if rng.random()<0.01: W[i,j]+=rng.normal(0.15,0.04)
    np.fill_diagonal(W,0)
    base=performance(W,mods)
    B=np.zeros(n)
    for v in range(n):
        W2=W.copy(); W2[v,:]=0; W2[:,v]=0
        B[v]=base-performance(W2,mods)
    g=gammas(W)
    Bs.append(B); Gs.append(g)
    ratios.append((np.quantile(B,0.99)/max(np.median(B),1e-9),
                   np.quantile(g,0.99)/np.median(g),
                   np.corrcoef(B,g)[0,1]))
B=np.concatenate(Bs); G=np.concatenate(Gs); ratios=np.array(ratios)
print("B(v) medijan",round(float(np.median(B)),5),"90%",round(float(np.quantile(B,0.9)),5),
      "99%",round(float(np.quantile(B,0.99)),5),"max",round(float(B.max()),5))
print("B99/B50 prosjek",round(float(ratios[:,0].mean()),2),
      "gamma99/gamma50",round(float(ratios[:,1].mean()),2))
print("korelacija B i gamma",round(float(ratios[:,2].mean()),3))
print("udio B > 5x medijan",round(float(np.mean(B>5*np.median(B))),3))
