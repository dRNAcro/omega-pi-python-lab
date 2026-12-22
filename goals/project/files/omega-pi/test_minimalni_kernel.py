import numpy as np
rng=np.random.default_rng(20261214)
# Agent predicts binary outcome from 6 features; rule drifts twice.
# Ablations: full Err+EC+ConPsi, no Err (blind), no EC (error seen, no update),
# no ConPsi (unbounded adaptation, identity drift penalized in wellbeing)
def run(mode, steps=900):
    w=rng.normal(0,0.1,6); w0=w.copy()
    rules=[rng.normal(0,1,6) for _ in range(3)]
    correct=0; wellbeing=0.0; identity=[]
    for t in range(steps):
        rule=rules[t//300]
        x=rng.normal(0,1,6)
        y=1 if x@rule+rng.normal(0,0.5)>0 else 0
        p=1/(1+np.exp(-x@w)); pred=1 if p>0.5 else 0
        err=y-p  # Err measurable
        if mode=='no_err': err=0.0
        if mode!='no_ec':
            lr=0.05
            grad=lr*err*x
            if mode=='full':  # ConPsi: bounded step, pull toward identity orbit
                n=np.linalg.norm(grad)
                if n>0.05: grad*=0.05/n
                grad-=0.002*(w-w0)
            w=w+grad
        correct+=pred==y
        drift=np.linalg.norm(w-w0)
        identity.append(np.exp(-drift))
        wellbeing+=(pred==y)-0.3*min(drift,2)
    return correct/steps, wellbeing/steps, float(np.mean(identity))
for mode in ['full','no_err','no_ec','no_conpsi']:
    res=np.array([run(mode) for _ in range(30)])
    print(mode, 'acc %.3f wellbeing %.3f identity %.3f'%tuple(res.mean(0)))
