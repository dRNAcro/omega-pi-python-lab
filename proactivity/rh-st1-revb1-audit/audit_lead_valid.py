import sys, json
sys.path.insert(0, '/home/hatch/workspace/proactivity/rh-st1-revb1')
import numpy as np
import test_rh_st1_revb1 as M
rng = np.random.default_rng(2026128002)
out={}
for k in (8,16):
    pilot=M.collect('pilot',k,M.PILOT_REPS); refs=M.pilot_reference(pilot,k)
    thr,_=M.calibrate_thresholds(pilot,refs,k); test=M.collect('test',k,M.TEST_REPS)
    for ramp in ('A','B'):
        per={}
        for truth in M.TRUTHS:
            for env in M.ENVS:
                for regime in ('DEG','SAMPLE'):
                    cell=f'{regime}-{ramp}'
                    eq=M.get(test,truth,env,cell,'eq')
                    cdev=M.c_dev_of(M.get(test,truth,env,cell,'z'),refs[(truth,env)])
                    teq=M.tau_eq_of(eq); tc=M.alarm_tau(cdev,thr[(truth,env)])
                    per[f'{truth}_{env}_{regime}']=np.where(teq<M.G,(tc<teq).astype(float),np.nan)
        def pooled(keys):
            vals=np.concatenate([per[x][np.isfinite(per[x])] for x in keys])
            boot=[]
            for _ in range(2000):
                num=den=0
                for x in keys:
                    arr=per[x]; idx=rng.integers(0,len(arr),size=len(arr))
                    v=arr[idx]; v=v[np.isfinite(v)]; num+=v.sum(); den+=len(v)
                boot.append(num/den)
            boot=np.array(boot)
            return {'p_early':float(vals.mean()),'n_collapses':int(len(vals)),
                    'ci':[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))]}
        allk=list(per); valid=[x for x in allk if not x.startswith('XOR2_OLD')]
        valid_defined=[x for x in valid if not x.startswith('AND2_NEW')]
        out[f'k{k}_{ramp}']={'all8':pooled(allk),'valid6_excl_xor_old':pooled(valid),
                             'valid_defined4':pooled(valid_defined),
                             'per_subcell':{x:{'n':int(np.isfinite(per[x]).sum()),
                                'p':(float(np.nanmean(per[x])) if np.isfinite(per[x]).any() else None)} for x in allk}}
        o=out[f'k{k}_{ramp}']
        print(f"k{k}_{ramp}: all8 {o['all8']['p_early']:.3f} (n={o['all8']['n_collapses']})  "
              f"valid6 {o['valid6_excl_xor_old']['p_early']:.3f} CI[{o['valid6_excl_xor_old']['ci'][0]:.3f},{o['valid6_excl_xor_old']['ci'][1]:.3f}] (n={o['valid6_excl_xor_old']['n_collapses']})  "
              f"valid_defined4 {o['valid_defined4']['p_early']:.3f} CI[{o['valid_defined4']['ci'][0]:.3f},{o['valid_defined4']['ci'][1]:.3f}] (n={o['valid_defined4']['n_collapses']})")
json.dump(out,open('/home/hatch/workspace/proactivity/rh-st1-revb1-audit/lead_valid_audit.json','w'),indent=2)
