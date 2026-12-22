import numpy as np

def make(n, rule, rng):
    X = rng.normal(size=(n, 8))
    if rule == "xor":
        y = ((X[:,0] > 0) ^ (X[:,1] > 0)).astype(float)
    else:
        y = (X[:,0] + X[:,1] - X[:,2] + rng.normal(0,0.5,n) > 0).astype(float)
    flip = rng.random(n) < 0.05
    y = np.where(flip, 1-y, y)
    return X, y

def pairs(X):
    prods = [(X[:,i]*X[:,j])[:,None] for i in range(8) for j in range(i,8)]
    return np.hstack([X]+prods)

def fit(X, y, lam_l1=0.0, lam_l2=0.0, steps=600, lr=0.5):
    mu, sd = X.mean(0), X.std(0)+1e-9
    Z = (X-mu)/sd
    w = np.zeros(Z.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1/(1+np.exp(-(Z@w+b)))
        g = Z.T@(p-y)/len(y) + lam_l2*w + lam_l1*np.sign(w)
        w -= lr*g; b -= lr*np.mean(p-y)
    return w, b, mu, sd

def score(model, X, y):
    w,b,mu,sd = model
    pred = (((X-mu)/sd)@w + b > 0).astype(float)
    return np.mean(pred==y), int(np.sum(np.abs(w)>0.05))

def run(rule, reps=40):
    methods = {
        "EC (sirove)":          (lambda X:X,     dict(lam_l2=0.001)),
        "EC+A4 (sirove)":       (lambda X:X,     dict(lam_l1=0.02)),
        "EC+gen (parovi)":      (pairs,          dict(lam_l2=0.001)),
        "EC+gen+A4 (parovi)":   (pairs,          dict(lam_l1=0.02)),
    }
    acc={k:[] for k in methods}; act={k:[] for k in methods}
    for r in range(reps):
        rng=np.random.default_rng(1000+r)
        Xtr,ytr=make(400,rule,rng); Xte,yte=make(2000,rule,rng)
        for name,(feat,kw) in methods.items():
            m=fit(feat(Xtr),ytr,**kw)
            a,c=score(m,feat(Xte),yte)
            acc[name].append(a); act[name].append(c)
    print(f"\nPRAVILO: {rule}  ponavljanja={reps}")
    for k in methods:
        print(f"{k:24s} tocnost={np.mean(acc[k]):.3f} +- {np.std(acc[k])/np.sqrt(reps):.3f}  aktivnih={np.mean(act[k]):.1f}")

run("xor")
run("linear")
