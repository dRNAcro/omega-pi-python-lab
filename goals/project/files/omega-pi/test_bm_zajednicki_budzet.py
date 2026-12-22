import numpy as np
rng=np.random.default_rng(41)
def trial(control=False):
    alphas=np.array([0.8,1.2,1.6]); Rtot=3.0
    # optimal allocation by marginal returns: water filling approx grid search
    best=None
    for r1 in np.linspace(0.1,2.8,55):
        for r2 in np.linspace(0.1,2.8-r1,55):
            r3=Rtot-r1-r2
            if r3<0.05: continue
            k=np.sum(1-np.exp(-alphas*np.array([r1,r2,r3])))
            if best is None or k>best[0]: best=(k,np.array([r1,r2,r3]))
    Ropt=best[1]; Req=np.array([1,1,1.])
    # nodes: 30 ordinary (each in one core, small direct kappa), 3 managers
    # manager quality: allocation = Req + q*(Ropt-Req), q from managers present
    managers=[0.55,0.30,0.15]  # contribution to allocation quality
    def kappas(remove=None):
        q=sum(m for i,m in enumerate(managers) if remove!=30+i)
        if control: q=0
        R=Req+q*(Ropt-Req)
        k=1-np.exp(-alphas*R)
        # ordinary node removal reduces its core kappa slightly
        if remove is not None and remove<30:
            k=k.copy(); k[remove//10]*=0.97
        return k
    base=kappas(); BM=[]; N=[]
    for v in range(33):
        d=base-kappas(remove=v)
        nphi=int(np.sum(d>0.005)); N.append(nphi)
        BM.append(nphi*np.sum(np.maximum(d,0)))
    return np.array(BM),np.array(N)
for name,control in [("zajednicki budzet s upravljacima",False),("kontrola bez upravljanja",True)]:
    BM,N=trial(control)
    print(name)
    print(" BM medijan",round(float(np.median(BM)),4),"max",round(float(BM.max()),4),
          "max/medijan",round(float(BM.max()/max(np.median(BM),1e-9)),1))
    print(" udio Nphi>=2",round(float(np.mean(N>=2)),3),"Nphi upravljaca",N[30:])
