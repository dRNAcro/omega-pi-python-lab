import numpy as np, sys
sys.path.insert(0,'/home/hatch/workspace/your_files/omega-pi')
from ref_statistika import bootstrap_ci, bootstrap_delta_ci

def run(mode, seed):
    rng=np.random.default_rng(seed)
    # 12 features, true rule sparse, drift at step 300 and 600
    w=np.zeros(12); core=np.zeros(12); core[:3]=1
    acc=[]; ident=[]
    for t in range(900):
        phase=t//300
        true=np.zeros(12); true[phase*3:(phase+1)*3]=[1.5,-1.2,1.0]
        x=rng.normal(0,1,12); y=1 if x@true+rng.normal(0,0.5)>0 else -1
        pred=1 if x@w>0 else -1
        acc.append(pred==y)
        err = (pred!=y)
        if mode=='bez_Err': err=False
        if err and mode!='bez_EC':
            grad = y*x*0.05
            if mode=='puni':
                # ConPsi: protect core dims, A4: shrink, A5: occasionally propose interaction
                grad[:3]*=0.3
                w = w*0.999 + grad
                if t%100==99: w[phase*3+1]+=0.1
            elif mode=='bez_ConPsi':
                w = w + grad
            elif mode=='bez_A4':
                grad[:3]*=0.3; w=w+grad
            elif mode=='bez_A5':
                grad[:3]*=0.3; w=w*0.999+grad
        ident.append(np.exp(-np.linalg.norm(w[:3]-np.array([1.5,-1.2,1.0]))/3))
    return np.mean(acc), np.mean(ident[-100:])

modes=['puni','bez_Err','bez_EC','bez_ConPsi','bez_A4','bez_A5']
res={m:[run(m,s) for s in range(200)] for m in modes}
for m in modes:
    a=[r[0] for r in res[m]]; i=[r[1] for r in res[m]]
    ma,lo,hi=bootstrap_ci(a,n_boot=2000); mi,ilo,ihi=bootstrap_ci(i,n_boot=2000)
    print(f"{m:12s} acc {ma:.3f} CI[{lo:.3f},{hi:.3f}] ident {mi:.3f} CI[{ilo:.3f},{ihi:.3f}]")
for m in modes[1:]:
    d,lo,hi=bootstrap_delta_ci([r[0] for r in res['puni']],[r[0] for r in res[m]],n_boot=2000)
    print(f"puni-{m} delta_acc {d:+.3f} CI[{lo:+.3f},{hi:+.3f}]")
