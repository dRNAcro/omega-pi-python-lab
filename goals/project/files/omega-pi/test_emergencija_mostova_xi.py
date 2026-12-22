import numpy as np
rng=np.random.default_rng(5)
def gammas(W,r=0.05):
    n=len(W); out=[]
    sr=max(abs(np.linalg.eigvals(W))); Wn=W/sr*0.92
    for i in range(n):
        x=np.zeros(n); x[i]=r; tot=0
        for t in range(50):
            x=np.tanh(Wn@x)*0.92; tot+=np.sum(np.abs(x))
        out.append(tot/r)
    return np.array(out)
for name,mode in [("kontrola: slucajna konsolidacija","random"),
                  ("EC konsolidacija + natjecanje + Xi rezanje","full")]:
    res=[]
    for trial in range(12):
        n=70
        W=rng.normal(0,0.5/np.sqrt(n),(n,n)); np.fill_diagonal(W,0)
        g0=gammas(W); R0=np.quantile(g0,0.99)/np.median(g0)
        patterns=[]
        for k in range(6):
            pat=rng.normal(0,1,n); pat[np.abs(pat)<1.3]=0; patterns.append(pat)
        for step in range(4000):
            stim=patterns[rng.integers(6)]*(0.7+0.6*rng.random())+rng.normal(0,0.35,n)
            x=np.tanh(W@stim+stim)
            if mode=="random":
                dW=0.0015*rng.normal(0,1,(n,n))*np.abs(np.outer(x,x))-0.001*W
            else:
                dW=0.0015*np.outer(x,x)-0.001*W
            W+=dW; np.fill_diagonal(W,0)
            if mode=="full":
                # competition: fixed incoming budget per node
                rows=np.sum(np.abs(W),axis=1,keepdims=True)
                W*= (1.2/np.maximum(rows,1e-9))**0.05
                # Xi pruning weakest 30% links periodically
                if step%500==499:
                    thr=np.quantile(np.abs(W),0.30)
                    W[np.abs(W)<thr]*=0.2
        g1=gammas(W); R1=np.quantile(g1,0.99)/np.median(g1)
        res.append((R0,R1,np.median(g1),g1.max(),np.mean(g1>3*np.median(g1))))
    res=np.array(res)
    print(name)
    print(" RGamma prije",round(float(res[:,0].mean()),2),"poslije",round(float(res[:,1].mean()),2),
          "medijan gamma",round(float(res[:,2].mean()),2),"max",round(float(res[:,3].mean()),2),
          "udio gamma>3x medijan",round(float(res[:,4].mean()),3))
