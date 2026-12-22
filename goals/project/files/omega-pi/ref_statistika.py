import numpy as np

def bootstrap_ci(data, n_boot=10000, alpha=0.05, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    x = np.asarray(data, dtype=float); n = len(x)
    boot = np.array([np.mean(rng.choice(x, size=n, replace=True)) for _ in range(n_boot)])
    return np.mean(x), np.percentile(boot, 100*alpha/2), np.percentile(boot, 100*(1-alpha/2))

def bootstrap_delta_ci(x, y, n_boot=10000, alpha=0.05, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    x = np.asarray(x, float); y = np.asarray(y, float)
    deltas = np.array([np.mean(rng.choice(x, len(x), True)) - np.mean(rng.choice(y, len(y), True)) for _ in range(n_boot)])
    return np.mean(x)-np.mean(y), np.percentile(deltas, 100*alpha/2), np.percentile(deltas, 100*(1-alpha/2))

def bootstrap_corr_ci(x, y, n_boot=10000, alpha=0.05, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    x = np.asarray(x); y = np.asarray(y); n = len(x)
    corrs = np.array([np.corrcoef(x[idx := rng.integers(0, n, n)], y[idx])[0,1] for _ in range(n_boot)])
    return np.corrcoef(x,y)[0,1], np.percentile(corrs, 100*alpha/2), np.percentile(corrs, 100*(1-alpha/2))

def holm_bonferroni(p_values, alpha=0.05):
    p = np.asarray(p_values, float); m = len(p); order = np.argsort(p)
    rejected = np.zeros(m, bool); thresholds = np.zeros(m); stop = False
    for rank, idx in enumerate(order):
        thresholds[idx] = alpha/(m-rank)
        if stop: continue
        if p[idx] <= thresholds[idx]: rejected[idx] = True
        else: stop = True
    return rejected, thresholds

def a8_test(vc, fitness_future_dict, alpha=0.05):
    from scipy.stats import pearsonr
    results=[]; pvals=[]
    for k, fitness in fitness_future_dict.items():
        rho,p = pearsonr(vc, fitness)
        _,lo,hi = bootstrap_corr_ci(vc, fitness, n_boot=2000)
        results.append({"k":k,"rho":float(rho),"p":float(p),"ci_low":float(lo),"ci_high":float(hi)})
        pvals.append(p)
    reject,thresh = holm_bonferroni(pvals, alpha)
    for i in range(len(results)):
        results[i]["holm_pass"]=bool(reject[i]); results[i]["holm_threshold"]=float(thresh[i])
    return results

if __name__ == "__main__":
    rng=np.random.default_rng(123); N=200; vc=rng.normal(0,1,N)
    out=a8_test(vc,{1:0.55*vc+rng.normal(0,0.8,N),5:rng.normal(0,1,N),10:-0.10*vc+rng.normal(0,1,N),20:-0.15*vc+rng.normal(0,1,N)})
    for r in out: print(f"k={r['k']:>2} rho={r['rho']:+.3f} CI=[{r['ci_low']:+.3f},{r['ci_high']:+.3f}] p={r['p']:.5f} Holm={r['holm_pass']}")
