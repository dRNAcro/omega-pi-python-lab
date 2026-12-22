import numpy as np
from collections import deque
rng=np.random.default_rng(9)
def gammas(W,r=0.05):
    n=len(W); out=[]
    sr=max(abs(np.linalg.eigvals(W))); Wn=W/sr*0.92
    for i in range(n):
        x=np.zeros(n); x[i]=r; tot=0
        for t in range(50):
            x=np.tanh(Wn@x)*0.92; tot+=np.sum(np.abs(x))
        out.append(tot/r)
    return np.array(out)
def betweenness(A):
    n=len(A); cb=np.zeros(n)
    adj=[list(np.where(A[i]>0)[0]) for i in range(n)]
    for s in range(n):
        S=[]; P=[[] for _ in range(n)]; sigma=np.zeros(n); sigma[s]=1
        d=-np.ones(n,dtype=int); d[s]=0; Q=deque([s])
        while Q:
            v=Q.popleft(); S.append(v)
            for w in adj[v]:
                if d[w]<0: Q.append(w); d[w]=d[v]+1
                if d[w]==d[v]+1: sigma[w]+=sigma[v]; P[w].append(v)
        delta=np.zeros(n)
        while S:
            w=S.pop()
            for v in P[w]:
                if sigma[w]>0: delta[v]+=sigma[v]/sigma[w]*(1+delta[w])
            if w!=s: cb[w]+=delta[w]
    return cb
cors_pop=[]; cors_bet=[]; top=[]
for trial in range(15):
    n=80; W=rng.normal(0,0.25/np.sqrt(n),(n,n))
    # three modules
    mods=[range(0,25),range(25,50),range(50,75)]
    for m in mods:
        for i in m:
            for j in m:
                if i!=j: W[i,j]+=rng.normal(0.10,0.02)
    # sparse bridges (not labeled to estimator)
    for a,b in [(10,30),(40,60),(20,70),(5,55)]:
        W[b,a]+=0.25; W[a,b]+=0.25
    np.fill_diagonal(W,0)
    g=gammas(W)
    pop=np.sum(np.abs(W),axis=0)+np.sum(np.abs(W),axis=1)
    A=(np.abs(W)>np.quantile(np.abs(W),0.85)).astype(int)
    bet=betweenness(A)
    cors_pop.append(np.corrcoef(pop,g)[0,1])
    cors_bet.append(np.corrcoef(bet,g)[0,1])
    top.append(g.max()/np.median(g))
print("korelacija gamma s popularnoscu (stupanj):",round(float(np.mean(cors_pop)),3))
print("korelacija gamma s izmedju-centralnoscu:",round(float(np.mean(cors_bet)),3))
print("gamma max/medijan:",round(float(np.mean(top)),2))
