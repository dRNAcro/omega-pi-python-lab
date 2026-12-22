import numpy as np
rng=np.random.default_rng(3)
def gammas(W,r=0.05):
    n=len(W); out=[]
    sr=max(abs(np.linalg.eigvals(W))); Wn=W/sr*0.92
    for i in range(n):
        x=np.zeros(n); x[i]=r; tot=0
        for t in range(50):
            x=np.tanh(Wn@x)*0.92; tot+=np.sum(np.abs(x))
        out.append(tot/r)
    return np.array(out)
for name,consolidate in [("bez konsolidacije (kontrola)",False),("s konsolidacijom EC+ConPsi",True)]:
    ratios=[]; meds=[]
    for trial in range(12):
        n=70
        W=rng.normal(0,0.5/np.sqrt(n),(n,n)); np.fill_diagonal(W,0)
        g0=gammas(W); r0=np.quantile(g0,0.99)/np.median(g0)
        # environment: recurring relational pattern on random subset each trial (not bridges)
        patterns=[]
        for k in range(6):
            pat=rng.normal(0,1,n); pat[np.abs(pat)<1.3]=0; patterns.append(pat)
        for step in range(3000):
            stim=patterns[rng.integers(6)]*(0.7+0.6*rng.random())+rng.normal(0,0.35,n)
            x=np.tanh(W@stim+stim)
            if consolidate:
                # Hebbian-like EC consolidation: coactive relations strengthen, others decay
                dW=0.0015*np.outer(x,x)-0.001*W
                W+=dW; np.fill_diagonal(W,0)
                # budget: keep total weight bounded
                W*= (np.sum(np.abs(W))/ (n*n*0.06))**-0.02
        g1=gammas(W); r1=np.quantile(g1,0.99)/np.median(g1)
        ratios.append((r0,r1)); meds.append((np.median(g0),np.median(g1),g1.max()))
    ratios=np.array(ratios); meds=np.array(meds)
    print(name)
    print(" gamma99/gamma50 prije",round(float(ratios[:,0].mean()),2),
          "poslije",round(float(ratios[:,1].mean()),2))
    print(" gamma medijan prije",round(float(meds[:,0].mean()),2),
          "poslije",round(float(meds[:,1].mean()),2),
          "max poslije",round(float(meds[:,2].mean()),2))
