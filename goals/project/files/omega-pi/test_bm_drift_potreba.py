import numpy as np
rng=np.random.default_rng(43)
def simulate(remove=None,control=False):
    # 3 cores, alpha phases rotate dominance; manager tracks alpha and reallocates
    R=np.array([1.,1.,1.]); Rtot=2.2  # scarce: below sum of minima
    managers=[0.6,0.3,0.1]
    q=0 if control else sum(m for i,m in enumerate(managers) if remove!=30+i)
    kappas=[]
    for phase in range(3):
        alphas=np.array([0.4,0.4,0.4]); alphas[phase]=2.2
        for t in range(120):
            # optimal allocation approx proportional to alpha
            Ropt=Rtot*alphas/alphas.sum()
            R=R+q*0.08*(Ropt-R)
            R=R/R.sum()*Rtot
            k=1-np.exp(-alphas*R)
            if remove is not None and remove<30:
                k=k.copy(); k[remove//10]*=0.97
            kappas.append(k.copy())
    return np.mean(kappas,axis=0)
for name,control in [("drift potreba + upravljaci",False),("kontrola bez upravljanja",True)]:
    base=simulate(control=control); BM=[]; N=[]
    for v in range(33):
        d=base-simulate(remove=v,control=control)
        nphi=int(np.sum(d>0.005)); N.append(nphi)
        BM.append(nphi*np.sum(np.maximum(d,0)))
    BM=np.array(BM); N=np.array(N)
    print(name,"bazni kappa",np.round(base,3))
    print(" BM medijan",round(float(np.median(BM)),4),"max",round(float(BM.max()),4),
          "udio Nphi>=2",round(float(np.mean(N>=2)),3),"Nphi upravljaca",N[30:])
