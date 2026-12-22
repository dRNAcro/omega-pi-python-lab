import numpy as np
rng_master = np.random.default_rng(20261214)
REGIMES = [np.array([0.70,0.20,0.10]), np.array([0.15,0.70,0.15]), np.array([0.20,0.20,0.60])]
W0 = np.array([0.45,0.35,0.20])

def run(mode, seed, noise_mu=0.0):
    rng = np.random.default_rng(seed)
    W = W0.copy(); rewards=[]; history=[]  # (candidates, true_r)
    rollbacks=0; changes=0; min_vcr=1.0; max_step=0.0
    recent=[]
    for t in range(300):
        r = REGIMES[t//100]
        cand = rng.random((8,3))
        pick = cand[np.argmax(cand @ W)]
        rew = float(pick @ r + rng.normal(0,0.02))
        rewards.append(rew); recent.append(rew); history.append((cand,r))
        if mode=="fixed" or (t+1)%20!=0 or t<39:
            continue
        # trigger: stagnation = recent mean not above previous block, or always
        triggered = True
        if mode in ("full","nocon","noisy_full","noisy_nocon"):
            prev = np.mean(rewards[-40:-20]); cur=np.mean(rewards[-20:])
            triggered = cur <= prev + 0.01
        if not triggered:
            continue
        # candidate mutations
        cands=[W]
        step = 0.30 if "nocon" in mode else 0.10
        for _ in range(24):
            d = rng.normal(0, step/1.5, 3); d -= d.mean()
            w = np.clip(W+d, 0.02, 0.90); w/=w.sum()
            if "nocon" not in mode and np.linalg.norm(w-W)>0.10:
                w = W + (w-W)*(0.10/np.linalg.norm(w-W)); w=np.clip(w,0.02,None); w/=w.sum()
            cands.append(w)
        # MU: counterfactual replay on last 40 episodes (spec: short simulation)
        def MU(w):
            vals=[]
            for cand_h, r_h in history[-40:]:
                p = cand_h[np.argmax(cand_h @ w)]
                vals.append(p @ r_h)
            return float(np.mean(vals)) + (rng.normal(0,noise_mu) if noise_mu else 0)
        scores=[MU(w) for w in cands]
        best=int(np.argmax(scores))
        if best!=0 and scores[best] > scores[0]+0.002:
            vcr = 1-np.linalg.norm(cands[best]-W)/np.sqrt(2)
            min_vcr=min(min_vcr,vcr); max_step=max(max_step,float(np.linalg.norm(cands[best]-W)))
            W=cands[best]; changes+=1
    return dict(mean=float(np.mean(rewards)), late=float(np.mean(rewards[200:])),
                mid=float(np.mean(rewards[100:200])), W=W, changes=changes,
                min_vcr=min_vcr, max_step=max_step)

for mode,noise in [("fixed",0),("full",0),("always",0),("nocon",0),("noisy_full",0.03),("noisy_nocon",0.03)]:
    res=[run(mode, 1000+i, noise) for i in range(200)]
    print(mode, "mean=%.4f mid=%.4f late=%.4f changes=%.1f minVCR=%.3f maxstep=%.3f W=%s"%(
        np.mean([r['mean'] for r in res]), np.mean([r['mid'] for r in res]),
        np.mean([r['late'] for r in res]), np.mean([r['changes'] for r in res]),
        np.min([r['min_vcr'] for r in res]), np.max([r['max_step'] for r in res]),
        np.round(np.mean([r['W'] for r in res],axis=0),3)))
