import numpy as np
rng=np.random.default_rng(11)
def gamma_dist(W,r=0.05,steps=60):
    n=len(W); gam=[]
    for i in range(n):
        x=np.zeros(n); x[i]=r; total=0
        for t in range(steps):
            x=np.tanh(W@x)*0.92
            total+=np.sum(np.abs(x))
            if np.sum(np.abs(x))<1e-6: break
        gam.append(total/r)
    return np.array(gam)
for name,build in [
 ("slucajna mreza",lambda n: rng.normal(0,0.55/np.sqrt(n),(n,n))),
 ("konsolidirana mreza (jezgra+mostovi)",None)]:
    gs=[]
    for trial in range(20):
        n=80
        if build: W=build(n)
        else:
            W=rng.normal(0,0.35/np.sqrt(n),(n,n))
            core=list(range(12))
            for i in core:
                for j in core:
                    if i!=j: W[i,j]+=rng.normal(0.16,0.03)
            # bridges from few nodes into core
            for b in [20,35,50]:
                for j in core: W[j,b]+=0.22
        np.fill_diagonal(W,0)
        sr=max(abs(np.linalg.eigvals(W)))
        W=W/sr*0.92
        gs.append(gamma_dist(W))
    g=np.concatenate(gs)
    print(name)
    print(" gamma medijan",round(float(np.median(g)),2),
          "90%",round(float(np.quantile(g,0.9)),2),
          "99%",round(float(np.quantile(g,0.99)),2),
          "max",round(float(g.max()),2),
          "udio gamma>5",round(float(np.mean(g>5)),3),
          "udio gamma>10",round(float(np.mean(g>10)),3))
