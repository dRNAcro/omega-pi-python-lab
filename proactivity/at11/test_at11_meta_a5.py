import numpy as np
rng_master = np.random.default_rng(20261214)
OPS = ["linear","pair/XOR","latent","symmetry","graph","hierarchy"]
# phases: target operator index, length. Designer sets environment only;
# agent never sees target, only success/failure of generated candidate.
PHASES = [(2,60),(4,60),(2,60)]  # latent -> graph -> latent

def run(variant, seed):
    rng = np.random.default_rng(seed)
    p = np.ones(len(OPS))/len(OPS)
    p0 = p.copy()
    eta = 0.35
    phase_success=[]; discovery=[]; entropies=[]
    for target,length in PHASES:
        succ=0; first=None
        for t in range(length):
            op = rng.choice(len(OPS), p=p)
            ok = rng.random() < (0.9 if op==target else 0.02)
            if ok:
                succ+=1
                if first is None: first=t+1
            if variant!="fixed":
                # multiplicative weights on observed success/failure of chosen operator
                reward = 1.0 if ok else -0.25
                p = p.copy(); p[op] *= np.exp(eta*reward)
                p/=p.sum()
                if variant=="meta_conpsi":
                    # ConPsi-style guard: entropy floor via prob floor+cap, renormalize iteratively
                    for _ in range(20):
                        p=np.clip(p,0.03,0.70); p/=p.sum()
                # meta_greedy: no guard, can collapse
        phase_success.append(succ/length)
        discovery.append(first if first is not None else length+1)
        entropies.append(float(-(p*np.log(p)).sum()))
    kl=float((p*np.log(p/p0)).sum())
    return phase_success, discovery, entropies, kl

for variant in ["fixed","meta_greedy","meta_conpsi"]:
    res=[run(variant, 1000+i) for i in range(300)]
    ps=np.mean([r[0] for r in res],axis=0)
    disc=np.median([r[1] for r in res],axis=0)
    ent=np.mean([r[2] for r in res],axis=0)
    kl=np.mean([r[3] for r in res])
    print(variant)
    print("  success by phase latent/graph/latent:", np.round(ps,3))
    print("  median steps to first success:", disc)
    print("  operator entropy by phase end:", np.round(ent,3), " max=ln6=",round(np.log(6),3))
    print("  mean KL(p_final||uniform):", round(kl,3))
