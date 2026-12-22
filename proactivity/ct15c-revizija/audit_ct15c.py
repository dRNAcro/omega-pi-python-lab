# Post-hoc literalna revizija CT-15C: reprodukcija iz cachea, isti seedovi.
import json, numpy as np, itertools
H='/home/hatch/workspace/proactivity/ct15c-pilot'
res=json.load(open(f'{H}/rezultati_ct15c_pilot.json'))
cache={k:json.load(open(f'{H}/cache_k{k}.json')) for k in (8,16)}
PRIMARY=['AND2','XOR2','ANDOR4','ORAND4']; WALL=['AND3','AND4','MAJ3','ANDOR3']
TRUTHS=PRIMARY+WALL; ENVS=['OLD','NEW']
keys=[(k,e,t) for k in (8,16) for e in ENVS for t in TRUTHS]
for k in (8,16):
    reps=[r['rep'] for r in cache[k]]
    print(f"cache k{k}: n={len(reps)} reps {min(reps)}..{max(reps)} unique={len(set(reps))} sorted={reps==sorted(reps)}")
fields=sorted(cache[8][0]['cells']['OLD']['AND2'].keys())
print("fields:",fields)
F={f:np.array([[r['cells'][e][t][f] for r in cache[k]] for (k,e,t) in keys],float) for f in fields}
# bootstrap identical to code
rng=np.random.default_rng(2026151000+777000); B=10000; reps_n=200
counts={}
for k in (8,16):
    idx=rng.integers(0,reps_n,size=(B,reps_n)); c=np.zeros((B,reps_n))
    for b in range(B): c[b]=np.bincount(idx[b],minlength=reps_n)
    counts[k]=c/reps_n
k_of=np.array([x[0] for x in keys]); boot={}
for f in fields:
    bm=np.empty((len(keys),B))
    for k in (8,16):
        rows=np.where(k_of==k)[0]; bm[rows]=F[f][rows]@counts[k].T
    boot[f]=bm
def rows_of(truths,envs,ks=(8,16)):
    return [i for i,x in enumerate(keys) if x[2] in truths and x[1] in envs and x[0] in ks]
def contrast(truths,envs,bm,cond,metric,ks=(8,16)):
    rows=rows_of(truths,envs,ks)
    f1,f0=f'b{bm}_{cond}_{metric}',f'b{bm}_C0_{metric}'
    est=float((F[f1][rows]-F[f0][rows]).mean())
    boots=(boot[f1][rows]-boot[f0][rows]).mean(axis=0)
    ci=[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))]
    p=2*min((boots<=0).mean(),(boots>=0).mean())
    return est,ci,float(p),len(rows)
def level(truths,envs,bm,cond,metric,ks=(8,16)):
    rows=rows_of(truths,envs,ks); return float(F[f'b{bm}_{cond}_{metric}'][rows].mean())

print("\n== 1. Reproduckija headline vs JSON ==")
for gname,truths in (('primary',PRIMARY),('wall',WALL)):
    for bm in (1,2):
        for cond,metric in (('C2','G_pool'),('C1','G_pool'),('C2','SEL'),('C2','E'),('C2','G_entry'),('C2','equivQ')):
            est,ci,p,n=contrast(truths,ENVS,bm,cond,metric)
            jk=f'{gname}_ALLENV_b{bm}_{cond}-C0_{metric}'
            j=res['contrasts'][jk]
            print(f"{jk}: cache d={est:+.6f} CI[{ci[0]:+.6f},{ci[1]:+.6f}] p={p:.4f} | JSON d={j['delta']:+.6f} CI[{j['ci95'][0]:+.6f},{j['ci95'][1]:+.6f}] p_raw={j['p_raw']} holm={j.get('holm_p')} match={abs(est-j['delta'])<1e-12 and abs(ci[0]-j['ci95'][0])<1e-9 and abs(ci[1]-j['ci95'][1])<1e-9}")
print("\n== table levels vs JSON (max abs diff) ==")
maxd=0; arg=None
groups={}
for gname,truths in (('primary',PRIMARY),('wall',WALL),('all',TRUTHS)):
    for ename,envs in (('OLD',['OLD']),('NEW',['NEW']),('ALLENV',ENVS)):
        groups[f'{gname}_{ename}']=(truths,envs,(8,16))
for kk in (8,16): groups[f'all_k{kk}']=(TRUTHS,ENVS,(kk,))
for gname,(truths,envs,ks) in groups.items():
    for bm in (1,2):
        for cond in ('C0','C1','C2'):
            v=res['table'][f'{gname}_b{bm}_{cond}']
            for metric,jk in (('E','E'),('G_entry','G_entry'),('G_pool','G_pool'),('SEL','SEL'),('equivQ','equivQ'),('pool_n','pool_n')):
                d=abs(level(truths,envs,bm,cond,metric,ks)-v[jk])
                if d>maxd: maxd,arg=d,(gname,bm,cond,metric)
print("max |cache-JSON| table =",maxd,arg)
# strata vs JSON
maxd=0
for i,(k,e,t) in enumerate(keys):
    for bm in (1,2):
        for cond in ('C0','C1','C2'):
            for m in ('E','G_entry','G_pool','SEL'):
                d=abs(F[f'b{bm}_{cond}_{m}'][i].mean()-res['strata'][f'k{k}_{e}_{t}'][f'b{bm}_{cond}_{m}'])
                maxd=max(maxd,d)
print("max |cache-JSON| strata =",maxd)
print("p_raw>1 u JSON:",[(k,v['p_raw']) for k,v in res['contrasts'].items() if v['p_raw']>1])
print("p_raw==0.0001 count:",sum(1 for v in res['contrasts'].values() if v['p_raw']==0.0001),"/",len(res['contrasts']))

print("\n== 2. Pooling: headline = prosjek celija ==")
for gname,truths in (('primary',PRIMARY),('wall',WALL)):
    for bm in (1,2):
        h,_ ,_,_=contrast(truths,ENVS,bm,'C2','G_pool')
        old,_,_,_=contrast(truths,['OLD'],bm,'C2','G_pool')
        new,_,_,_=contrast(truths,['NEW'],bm,'C2','G_pool')
        k8,_,_,_=contrast(truths,ENVS,bm,'C2','G_pool',(8,))
        k16,_,_,_=contrast(truths,ENVS,bm,'C2','G_pool',(16,))
        print(f"{gname} b{bm}: headline {h:+.4f} = (OLD {old:+.4f}+NEW {new:+.4f})/2 = {(old+new)/2:+.4f}; k8 {k8:+.4f} k16 {k16:+.4f} avg {(k8+k16)/2:+.4f}")
        for t in truths:
            d,ci,p,n=contrast([t],ENVS,bm,'C2','G_pool')
            do,_,_,_=contrast([t],['OLD'],bm,'C2','G_pool')
            dn,_,_,_=contrast([t],['NEW'],bm,'C2','G_pool')
            print(f"   {t}: ALLENV {d:+.4f} OLD {do:+.4f} NEW {dn:+.4f}")
print("all b1 k8/k16 (report robust):",contrast(TRUTHS,ENVS,1,'C2','G_pool',(8,))[0],contrast(TRUTHS,ENVS,1,'C2','G_pool',(16,))[0])

print("\n== 3. dG10 primarna b1 vs b2 per-cell ==")
rows=rows_of(PRIMARY,ENVS)
d1=(F['b1_C1_G_pool'][rows]-F['b1_C0_G_pool'][rows])
d2=(F['b2_C1_G_pool'][rows]-F['b2_C0_G_pool'][rows])
print("cells",d1.size,"d1 sum",d1.sum(),"d2 sum",d2.sum(),"identical vectors:",bool((d1==d2).all()))
for i,r in enumerate(rows):
    if d1[i].sum() or d2[i].sum():
        print(keys[r],"b1 gains reps",np.where(d1[i]!=0)[0].tolist(),"b2 gains reps",np.where(d2[i]!=0)[0].tolist())
rows=rows_of(WALL,ENVS)
for bm in (1,2):
    d=(F[f'b{bm}_C1_G_pool'][rows]-F[f'b{bm}_C0_G_pool'][rows])
    print(f"wall b{bm} dG10 sum {d.sum():.0f}/{d.size}")
    for i,r in enumerate(rows):
        if d[i].sum(): print("  ",keys[r],int(d[i].sum()))

print("\n== 4. E/G dekompozicija razine + delte ==")
for gname,truths in (('primary',PRIMARY),('wall',WALL)):
    for envs,ename in ((ENVS,'ALLENV'),(['OLD'],'OLD'),(['NEW'],'NEW')):
        for bm in (1,2):
            s=f"{gname} {ename} b{bm}: "
            for cond in ('C0','C1','C2'):
                E=level(truths,envs,bm,cond,'E'); Ge=level(truths,envs,bm,cond,'G_entry'); Gp=level(truths,envs,bm,cond,'G_pool')
                s+=f"{cond} E{E:.4f}/Ge{Ge:.4f}/Gp{Gp:.4f} lossR{E-Ge:.4f} lossP{Ge-Gp:.4f} | "
            print(s)
print("\nlossPool exact (JSON table):")
for g in ('primary_ALLENV','wall_ALLENV','wall_OLD','all_ALLENV'):
    for bm in (1,2):
        print(g,bm,{c:res['table'][f'{g}_b{bm}_{c}']['loss_pool'] for c in ('C0','C1','C2')},
              "loss_repr",{c:round(res['table'][f'{g}_b{bm}_{c}']['loss_repr'],4) for c in ('C0','C1','C2')})
# per-cell lossPool>0 count
for bm in (1,2):
    for cond in ('C0','C1','C2'):
        lp=F[f'b{bm}_{cond}_G_entry']-F[f'b{bm}_{cond}_G_pool']
        print(f"b{bm} {cond}: cells G_entry=1&G_pool=0: {int((lp>0).sum())}/{lp.size}; G_entry cells {int(F[f'b{bm}_{cond}_G_entry'].sum())}; E cells {int(F[f'b{bm}_{cond}_E'].sum())}; E=1&Ge=0 {int(((F[f'b{bm}_{cond}_E']>0)&(F[f'b{bm}_{cond}_G_entry']==0)).sum())}")

print("\n== 5. Mehanizam: primarna OLD b1 prijelazi C0->C2 ==")
for gname,truths,envs in (('primary OLD',PRIMARY,['OLD']),('primary NEW',PRIMARY,['NEW']),
                          ('wall OLD',WALL,['OLD']),('wall NEW',WALL,['NEW']),
                          ('primary OLD b2',PRIMARY,['OLD'])):
    bm=2 if 'b2' in gname else 1
    rows=rows_of(truths,envs)
    e0=F[f'b{bm}_C0_E'][rows].ravel(); e2=F[f'b{bm}_C2_E'][rows].ravel()
    g0=F[f'b{bm}_C0_G_pool'][rows].ravel(); g2=F[f'b{bm}_C2_G_pool'][rows].ravel()
    print(f"{gname} b{bm} n={e0.size}: E C0 {e0.mean():.4f} C2 {e2.mean():.4f}; E 1->0 {int(((e0==1)&(e2==0)).sum())} 0->1 {int(((e0==0)&(e2==1)).sum())} 1->1 {int(((e0==1)&(e2==1)).sum())} 0->0 {int(((e0==0)&(e2==0)).sum())}; "
          f"G 1->0 {int(((g0==1)&(g2==0)).sum())} 0->1 {int(((g0==0)&(g2==1)).sum())}; "
          f"nclean C0 {F[f'b{bm}_C0_nclean'][rows].mean():.1f} C2 {F[f'b{bm}_C2_nclean'][rows].mean():.1f}; "
          f"ne C0 {F[f'b{bm}_C0_ne'][rows].mean():.0f} C2 {F[f'b{bm}_C2_ne'][rows].mean():.0f}; "
          f"nnodes C0 {F[f'b{bm}_C0_nnodes'][rows].mean():.0f} C2 {F[f'b{bm}_C2_nnodes'][rows].mean():.0f} equal_all={bool((F[f'b{bm}_C0_nnodes'][rows]==F[f'b{bm}_C2_nnodes'][rows]).all())}")
for t in PRIMARY:
    rows=rows_of([t],['OLD'])
    print(t,"OLD b1 E C0",F['b1_C0_E'][rows].mean(),"C2",F['b1_C2_E'][rows].mean(),
          "G C0",F['b1_C0_G_pool'][rows].mean(),"C2",F['b1_C2_G_pool'][rows].mean(),
          "by k E C2",[F['b1_C2_E'][rows_of([t],['OLD'],(k,))].mean() for k in (8,16)],
          "G C0 by k",[F['b1_C0_G_pool'][rows_of([t],['OLD'],(k,))].mean() for k in (8,16)])
for t in WALL:
    rows=rows_of([t],['OLD'])
    print(t,"OLD b1 E C0",round(F['b1_C0_E'][rows].mean(),4),"C2",round(F['b1_C2_E'][rows].mean(),4),
          "G C0",round(F['b1_C0_G_pool'][rows].mean(),4),"C2",round(F['b1_C2_G_pool'][rows].mean(),4))

print("\n== 6. hist checks ==")
for bm in (1,2):
    print(f"b{bm} C1_same_history mean {F[f'b{bm}_C1_same_history'].mean()} unique {np.unique(F[f'b{bm}_C1_same_history'])}",
          f"C2 hist_diff mean {F[f'b{bm}_C2_hist_diff_C0'].mean()} C0 {F[f'b{bm}_C0_hist_diff_C0'].mean()} C1 {F[f'b{bm}_C1_hist_diff_C0'].mean()}")
print("\n== 7. SEL razine/equivQ/Qsize/pool_n ==")
for gname,truths in (('primary',PRIMARY),('wall',WALL)):
    for bm in (1,2):
        print(gname,bm,{c:(round(level(truths,ENVS,bm,c,'SEL'),4),round(level(truths,ENVS,bm,c,'equivQ'),4),
              round(level(truths,ENVS,bm,c,'Qsize'),1),round(level(truths,ENVS,bm,c,'pool_n'),0)) for c in ('C0','C1','C2')},
              "dSEL",contrast(truths,ENVS,bm,'C2','SEL')[:3],"dequivQ",contrast(truths,ENVS,bm,'C2','equivQ')[:3])
print("\n== 8. primarna b2 steta po k/env ==")
for ks in ((8,),(16,)):
    for envs in (ENVS,['OLD'],['NEW']):
        print(ks,envs,contrast(PRIMARY,envs,2,'C2','G_pool',ks))
print("\n== 9. ne vs beam (pool top-beam) ==")
for k in (8,16):
    rows=rows_of(TRUTHS,ENVS,(k,))
    for bm in (1,2):
        print(f"k{k} b{bm} beam={128*bm if k==8 else 512*bm} ne C0 mean {F[f'b{bm}_C0_ne'][rows].mean():.0f} min {F[f'b{bm}_C0_ne'][rows].min():.0f} C2 mean {F[f'b{bm}_C2_ne'][rows].mean():.0f}")
