import numpy as np
rng=np.random.default_rng(21)
def adapt(remove=None):
    n=30
    # true rule R1 then drift R2: weights flip on subset
    w1=np.zeros(n); w1[:10]=rng.normal(0,1,10)
    w2=w1.copy(); w2[:6]*=-1; w2[10:16]=rng.normal(0,1,6)
    # agent learns R1
    theta=np.zeros(n)
    for t in range(800):
        x=rng.normal(0,1,n); y=np.sign(x@w1)
        theta+=0.05*(y-np.tanh(x@theta))*x
    if remove is not None: theta[remove]=0
    # drift adaptation, measure AUC perf over 300 steps, removed var frozen
    perfs=[]
    for t in range(300):
        x=rng.normal(0,1,n); y=np.sign(x@w2)
        pred=np.sign(x@theta) if x@theta!=0 else 1
        perfs.append(pred==y)
        grad=0.05*(y-np.tanh(x@theta))*x
        if remove is not None: grad[remove]=0
        theta+=grad
    return float(np.mean(perfs))
# average over seeds by reseeding inside? use global rng sequence, repeat base
base=np.mean([adapt() for _ in range(8)])
B=[]
for v in range(30):
    B.append(base-np.mean([adapt(remove=v) for _ in range(8)]))
B=np.array(B)
print("kappa_adapt bazni",round(float(base),3))
print("B medijan",round(float(np.median(B)),4),"90%",round(float(np.quantile(B,0.9)),4),
      "max",round(float(B.max()),4))
print("B po varijablama",np.round(B,3))
print("udio B>0.05",round(float(np.mean(B>0.05)),3))
