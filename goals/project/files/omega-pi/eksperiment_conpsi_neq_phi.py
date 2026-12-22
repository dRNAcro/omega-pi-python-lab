import numpy as np
rng=np.random.default_rng(7)
# Agent: 24 vars. Environment rewards disjoint subsets.
# ConPsi = law: consolidation rate eta, defense strength, error response gain g.
# PhiI = top consolidated vars in each environment.
def run(env_core, eta, gain, steps=2500):
    n=24; C=np.zeros(n); contrib=np.zeros(n)
    for t in range(steps):
        x=rng.normal(0,1,n)
        y=np.sum(x[env_core])
        # error contribution per var: core vars reduce error
        red=np.zeros(n); red[env_core]=np.abs(x[env_core])
        red+=rng.normal(0,0.15,n)
        contrib=0.995*contrib+red
        # consolidation law (ConPsi): C grows with error reduction, decays otherwise
        C+=eta*(gain*np.maximum(red,0)-0.35*C)
        C=np.clip(C,0,3)
    phi=set(np.argsort(-C)[:6].tolist())
    # reflexive pattern R: response of C to standardized error pulses per var class
    R=[]
    for eps in [0.1,0.3,0.6,1.0]:
        dC=eta*(gain*eps-0.35*np.mean(C))
        R.append(dC)
    return phi, np.array(R), C
envs=[list(range(0,6)),list(range(6,12)),list(range(12,18))]
for name,eta,gain in [("isti ConPsi",0.08,1.0),("razlicit ConPsi (kontrola)",None,None)]:
    phis=[]; Rs=[]
    for i,e in enumerate(envs):
        if eta is None:
            phi,R,C=run(e,0.02+0.07*i,0.4+0.8*i)
        else:
            phi,R,C=run(e,eta,gain)
        phis.append(phi); Rs.append(R)
    jac=[len(phis[i]&phis[j])/len(phis[i]|phis[j]) for i in range(3) for j in range(i+1,3)]
    # normalize R shape, cosine similarity
    cos=[]
    for i in range(3):
        for j in range(i+1,3):
            a,b=Rs[i],Rs[j]
            cos.append(float(1-np.linalg.norm(a-b)/(np.linalg.norm(a)+np.linalg.norm(b))))
    print(name)
    print(" PhiI skupovi:",[sorted(p) for p in phis])
    print(" PhiI Jaccard preklapanje:",np.round(jac,3),"prosjek",round(float(np.mean(jac)),3))
    print(" ConPsi obrazac slicnost:",np.round(cos,3),"prosjek",round(float(np.mean(cos)),3))
