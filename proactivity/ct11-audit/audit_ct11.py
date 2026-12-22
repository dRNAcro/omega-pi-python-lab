import json, numpy as np, os
H=os.path.expanduser('~/workspace/proactivity/a5-ct11-corrpen-isolation')
TRUTHS=['AND2','XOR2','ANDOR4','ORAND4']; ENVS=['OLD','NEW']; EPS=['0.01','0.02','0.05']
rng=np.random.default_rng(20261217)
def boot(per_rep):
    per_rep=np.asarray(per_rep,float); B=10000
    idx=rng.integers(0,len(per_rep),size=(B,len(per_rep)))
    bm=per_rep[idx].mean(axis=1)
    return float(per_rep.mean()), [float(np.percentile(bm,2.5)),float(np.percentile(bm,97.5))]
out={}
for k in (8,16):
    reps=json.load(open(f'{H}/cache_k{k}.json'))
    out[str(k)]={}
    for G in ('G1','G2'):
        out[str(k)][G]={}
        for env in ENVS+['ALL']:
            # per rep arrays over truth x eps (env fixed or both)
            rows=[]
            for r in reps:
                vals=[]
                envs=ENVS if env=='ALL' else [env]
                for t in TRUTHS:
                    for e in envs:
                        cell=r['cells'][t][e]
                        if G=='G1':
                            d_on=d_off=cell['G1']['diag']; c_on=cell['G1']['conds']['ON']; c_off=cell['G1']['conds']['OFF']
                        else:
                            d_on=cell['G2']['ON']['diag']; d_off=cell['G2']['OFF']['diag']
                            c_on=cell['G2']['ON']['conds']; c_off=cell['G2']['OFF']['conds']
                        for eps in EPS:
                            on,off=c_on[eps],c_off[eps]
                            vals.append(dict(
                                deq=on['equiv']-off['equiv'],
                                pool_on=d_on['pool_equiv'],pool_off=d_off['pool_equiv'],
                                in_on=on['equiv_in'],in_off=off['equiv_in'],
                                eq_on=on['equiv'],eq_off=off['equiv'],
                                both_in=on['equiv_in'] and off['equiv_in'],
                                on_only=on['equiv_in'] and not off['equiv_in'],
                                off_only=off['equiv_in'] and not on['equiv_in'],
                                neither=(not on['equiv_in']) and (not off['equiv_in']),
                                both_pool=d_on['pool_equiv'] and d_off['pool_equiv'],
                            ))
                rows.append(vals)
            def macro(key, cond=None):
                # per-rep mean over cells (optionally conditional cells; nan if none)
                pr=[]
                for vals in rows:
                    xs=[v[key] for v in vals if cond is None or v[cond]]
                    pr.append(np.mean(xs) if xs else np.nan)
                pr=np.array(pr,float); pr=pr[~np.isnan(pr)]
                return boot(pr)
            def rate(key, cond):
                num=sum(v[key] for vals in rows for v in vals if v[cond])
                den=sum(1 for vals in rows for v in vals if v[cond])
                return float(num/den) if den else None, int(den)
            d,ci=macro('deq')
            # strata shares and eq contribution to deq (unconditional per cell)
            strata={}
            for s in ('both_in','on_only','off_only','neither'):
                share=np.mean([v[s] for vals in rows for v in vals])
                contrib=np.mean([(v['eq_on']-v['eq_off']) if v[s] else 0 for vals in rows for v in vals])
                eqon,_=rate('eq_on',s); eqoff,_=rate('eq_off',s)
                strata[s]={'share':float(share),'deq_contrib':float(contrib),'eq_on':eqon,'eq_off':eqoff}
            # common-support access/select paired diffs (macro over reps, conditional cells)
            acc_d,acc_ci=macro('in_on','both_pool')  # placeholder replaced below
            # proper paired diffs:
            def paired_diff(a,b,cond):
                pr=[]
                for vals in rows:
                    xs=[v[a]-v[b] for v in vals if v[cond]]
                    if xs: pr.append(np.mean(xs))
                return boot(pr)
            acc=paired_diff('in_on','in_off','both_pool')
            sel=paired_diff('eq_on','eq_off','both_in')
            out[str(k)][G][env]={
                'deq':d,'deq_ci':ci,
                'pool_on':float(np.mean([v['pool_on'] for vals in rows for v in vals])),
                'pool_off':float(np.mean([v['pool_off'] for vals in rows for v in vals])),
                'joint_in_on':float(np.mean([v['in_on'] for vals in rows for v in vals])),
                'joint_in_off':float(np.mean([v['in_off'] for vals in rows for v in vals])),
                'access_common_pool_diff':acc[0],'access_common_pool_ci':acc[1],
                'select_common_in_diff':sel[0],'select_common_in_ci':sel[1],
                'strata':strata}
            print(k,G,env,'dEQ',round(d,3),[round(x,3) for x in ci],
                  'acc_common',round(acc[0],3),[round(x,3) for x in acc[1]],
                  'sel_common',round(sel[0],3),[round(x,3) for x in sel[1]],
                  'strata',{s:(round(v['share'],3),round(v['deq_contrib'],3)) for s,v in strata.items()})
json.dump(out,open(os.path.expanduser('~/workspace/proactivity/ct11-audit/audit_ct11.json'),'w'),indent=1)

# By truth x env, G1 only
print('\nBY TRUTH G1')
for k in (8,16):
    reps=json.load(open(f'{H}/cache_k{k}.json'))
    for t in TRUTHS:
        for env in ENVS:
            vals=[]
            for r in reps:
                cell=r['cells'][t][env]
                for eps in EPS:
                    on=cell['G1']['conds']['ON'][eps]; off=cell['G1']['conds']['OFF'][eps]
                    vals.append((on['equiv']-off['equiv'], on['equiv_in'] and off['equiv_in'],
                                 on['equiv_in'] and not off['equiv_in'], off['equiv_in'] and not on['equiv_in']))
            a=np.array(vals,float)
            print(k,t,env,'dEQ',round(a[:,0].mean(),3),'both',round(a[:,1].mean(),3),'on_only',round(a[:,2].mean(),3),'off_only',round(a[:,3].mean(),3))
