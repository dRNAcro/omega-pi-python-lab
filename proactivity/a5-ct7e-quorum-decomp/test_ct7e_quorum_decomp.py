"""CT-7e (prijedlog): dekompozicija k16 AND2 NEW EQ neuspjeha iz CT-7d Rev A.
Isti seedovi/aparat kao CT-7d Rev A static AND2 NEW. Pitanje zapisano prije izvedbe:
je li EQ 1/200 na k16 posljedica (a) ekvivalentnog kandidata izvan eps=0.02 kvoruma,
(b) manjeg neekvivalentnog kandidata unutar kvoruma (min-size gubi), ili
(c) RA bodovanja unutar kvoruma (VU_ONLY uspijeva, RA_FULL ne)?
Mjerimo po rep: equiv u poolu, equiv u kvorumu, min size equiv u kvorumu vs
VU_ONLY/RA_FULL pick size, score-gap najboljeg equiv kandidata prema lideru,
eps potreban za ulazak equiv kandidata. 200 rep/k, k8/k16. Nije kanon."""
import sys, json
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct7d-reva')
import numpy as np
import test_a5_ct7d_reva as M

# CT4 import inside module
CT4 = M.CT4
out={}
for k in (8,16):
    rows=[]
    for rep in range(200):
        dr=M.base_draws(k,rep)
        d,envB,Xtr,ytr,evals,dc=M.dataset(k,'AND2','NEW',dr)
        cand,gen=CT4.build_candidates(k,d,envB,'AND2')
        pool=M.BitPool(cand,2+k)
        def acc(ph):
            X,y=evals[ph]; err,_,_=pool.err_corr(X,y); return 1-err
        ab,aa=acc('before'),acc('after'); cf=aa/np.where(ab>0,ab,np.nan)
        abz,aaz=acc('before_z'),acc('after_z'); cfz=aaz/np.where(abz>0,abz,np.nan)
        cell=M.static_cell(pool,Xtr,ytr,cf,cfz)
        score=pool.errA0+0.10*pool.corrpen0
        j=cell['leader']; qidx=pool.seq_order[score[pool.seq_order]<=score[j]+M.EPS0]
        eq=np.where(pool.equiv>0.5)[0]
        eq_q=[i for i in eq if i in set(qidx.tolist())]
        rows.append(dict(rep=rep,Q=cell['Q'],pool_eq=len(eq)>0,n_eq_pool=len(eq),
            eq_in_q=len(eq_q)>0,n_eq_q=len(eq_q),
            min_size_eq_q=float(pool.size[eq_q].min()) if eq_q else None,
            min_size_q=float(pool.size[qidx].min()),
            vu_eq=cell['arms']['VU_ONLY']['equiv'],vu_size=cell['arms']['VU_ONLY']['size'],
            ra_eq=cell['arms']['RA_FULL']['equiv'],ra_size=cell['arms']['RA_FULL']['size'],
            novu_eq=cell['arms']['RA_NOVU']['equiv'],
            best_eq_gap=float(score[eq].min()-score[j]) if len(eq) else None,
            min_size_eq_pool=float(pool.size[eq].min()) if len(eq) else None))
    def rate(key): return float(np.mean([r[key] for r in rows]))
    fail=[r for r in rows if r['ra_eq']<0.5]
    summ=dict(k=k,n=len(rows),Q_med=float(np.median([r['Q'] for r in rows])),
      pool_eq_rate=rate('pool_eq'),eq_in_q_rate=rate('eq_in_q'),
      vu_eq_rate=rate('vu_eq'),ra_eq_rate=rate('ra_eq'),novu_eq_rate=rate('novu_eq'),
      n_ra_fail=len(fail),
      fail_eq_not_in_q=int(sum(1 for r in fail if not r['eq_in_q'])),
      fail_eq_in_q_but_smaller_noneq=int(sum(1 for r in fail if r['eq_in_q'] and r['min_size_q']<r['min_size_eq_q'])),
      fail_eq_in_q_min_size_is_eq_but_ra_missed=int(sum(1 for r in fail if r['eq_in_q'] and r['min_size_q']>=r['min_size_eq_q'])),
      best_eq_gap_med=float(np.median([r['best_eq_gap'] for r in rows])),
      best_eq_gap_p25=float(np.percentile([r['best_eq_gap'] for r in rows],25)),
      best_eq_gap_p75=float(np.percentile([r['best_eq_gap'] for r in rows],75)),
      eps_needed_for_90pct_eq_in_q=float(np.percentile([r['best_eq_gap'] for r in rows],90)),
      min_size_eq_pool_med=float(np.median([r['min_size_eq_pool'] for r in rows])),
      min_size_q_med=float(np.median([r['min_size_q'] for r in rows])))
    out[str(k)]=dict(summary=summ,rows=rows)
    print(json.dumps(summ,indent=1))
json.dump(out,open('/home/hatch/workspace/proactivity/a5-ct7e-quorum-decomp/rezultati_ct7e.json','w'),indent=1)
