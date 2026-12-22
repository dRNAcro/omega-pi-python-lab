#!/usr/bin/env python3
"""
CT-13 Rev D konstrukcijski pilot sa sintetičkim kontrolama.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Kontekst AR169. Pilot NE donosi potvrdnu presudu razdvojivosti.
Sintetički slučajevi jasno označeni, NISU empirijski nalazi.

DIZAJN ZAKLJUČAN PRIJE IZVEDBE:
Empirijski: 200 rep/k, k8/k16, svježi seedovi BASE=2026144000,
AND2/XOR2/ANDOR4/ORAND4, OLD/NEW, identični poolovi,
ćelije P OFF/CP x Q Q0 eps0.02/Q1 tie_frac0.05 x S S0/S1
(isti aparat kao M1/MF i lokalni OOS pilot).
D1 upareni kontrasti po repu bez post-treatment uvjetovanja:
DeltaS(P,Q)=EQ(S1)-EQ(S0), DeltaP(Q,S)=EQ(CP)-EQ(OFF),
DeltaQ(P,S)=EQ(Q1)-EQ(Q0). Makro i po k/okolini/istini,
bootstrap CI preko repova (isti rep indeks oba k, B=1000),
procjena n za CI poluširinu 0.02 iz sd uparenog kontrasta.
Z primarno zpool (11 predselekcijskih pool statistika, isti za
sve ćelije repa, bez equiv/EQ/odabira).
D2 cross-transfer na razini stratum-ćelijskih sredina DeltaS
po parnosti repova (svaka polovica 100 repova, 64 vrijednosti
po polovici; Z = sredina zpool stratuma u polovici):
treniraj M0 Delta=f(Z) na Q0 jednoj polovici, testiraj Q1
drugoj polovici i sve simetrične kombinacije; analogno DeltaP
preko S. Lokalni usporednik isti rep-split unutar iste
realizacije (Q0->Q0, Q1->Q1), da cross i local imaju isti
odnos prema stratumima/poolovima. Zajednička potpora: udio test Z komponenti
unutar train min-max i max |SMD| train/test, prije evaluacije
presude (prijavljeno, ćelije se ne odbacuju).
D3 M0 Delta=f(Z) vs M1 Delta=f(Z,realizacija,realizacija x
linearni Z-sažetak?) -- NE: M1 = f(Z, Q, P) za DeltaS bez
interakcija s istinom/okolinom/k i bez saturiranih identiteta;
ista ridge klasa lambda=1, standardizacija train, leave-one-
stratum-out OOS (sve realizacije stratuma vani). Analogno
DeltaP M1=f(Z,S,Q).
JEDAN GLAVNI FALSIFIKACIJSKI KRITERIJ (unaprijed):
invarijantnost prijenosa DeltaS preko Q odbacuje se u pilotu
ako je cross-transfer MAE M0 (prosjek Q0->Q1 i Q1->Q0)
veći od lokalnog OOS MAE M0 za >0.05 EQ jedinica I bootstrap
CI razlike (resampling stratuma, B=1000, bez refita na
resampliranim predikcijama) isključuje 0. Ako je razlika
<=0.02 uz CI unutar [-0.02,0.02], invarijantnost podržana u
pilotu. Inače neidentificirano/mješovito. Isti kriterij na
sintetičkim kontrolama.
D4 negativne kontrole: (a) permutirani identitet Q oznaka
DeltaS (seed zaključan) -- cross-transfer razlika treba pasti;
(b) score-blind: DeltaP pri Q1,S1 strukturno 0 (provjera
implementacije, ne dokaz); (c) placebo Delta S1-S1 i P-P = 0;
(d) model bez Z (samo sredina train) cross-transfer MAE;
(e) curenje poolova: lokalni OOS ostavlja cijeli stratum vani,
cross-transfer trenira/testira različite Q realizacije istih
stratuma -- Z stratuma viđen u train, prijavljeno kao ograda;
rep-razina cross-transfer s disjunktnim repovima sekundarno.
SINTETIČKE KONTROLE (označene, nisu empirijski nalazi):
isti Z dizajn stratuma (16 stratuma x P x Q = 64 DeltaS
ćelije), f(Z)=0.30*tanh(standardizirani linearni sažetak
zpool s fiksnim težinama [1,-.5,.5,0...]/norma).
Jedan mehanizam: Delta = f(Z) + šum SE=0.05 po polovici (sd Delta sredine
pri 100 rep, red veličine empirijskog).
Više mehanizama: Delta = f(Z) + (Q-0.5)*0.30*sign(sažetak)
+ isti šum; marginalna sredina usklađena (Q simetričan),
varijanca veća za interakciju -- prijavljeno.
20 sintetičkih replikacija po slučaju, fiksni seedovi,
isti D2 kriterij bez CI (točkasti prag 0.05/0.02) po
replikaciji; presuda diskriminativna ako se raspodjele
presuda razlikuju (većina jedan=podržana/neidentificirano
bez odbacivanja, većina više=odbacivanje).
Bez retuninga, bez mijenjanja Z/granica nakon EQ.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-m1mf-pilot')
import test_ct13_m1mf_pilot as M
M.BASE = 2026144000
M.CT13.BASE = M.BASE
BASE = M.BASE; REPS = 200
TRUTHS, ENVS = M.TRUTHS, M.ENVS
HERE = os.path.dirname(os.path.abspath(__file__))

def eq(r, env, truth, P, Q, S):
    return r['cells'][env][truth][f'{P}_{Q}_{S}']['eq']

def contrasts(reps_by_k):
    """Per-rep kontrasti makro i stratum sredine."""
    out = {}
    # per-rep makro DeltaS/P/Q (prosjek preko stratuma i ostalih faktora)
    per = {'dS': [], 'dP': [], 'dQ': []}
    for k in (8, 16):
        for r in reps_by_k[k]:
            dS = [eq(r,e,t,P,Q,'S1')-eq(r,e,t,P,Q,'S0')
                  for e in ENVS for t in TRUTHS for P in ('OFF','CP')
                  for Q in ('Q0','Q1')]
            dP = [eq(r,e,t,'CP',Q,S)-eq(r,e,t,'OFF',Q,S)
                  for e in ENVS for t in TRUTHS for Q in ('Q0','Q1')
                  for S in ('S0','S1')]
            dQ = [eq(r,e,t,P,'Q1',S)-eq(r,e,t,P,'Q0',S)
                  for e in ENVS for t in TRUTHS for P in ('OFF','CP')
                  for S in ('S0','S1')]
            per['dS'].append(float(np.mean(dS)))
            per['dP'].append(float(np.mean(dP)))
            per['dQ'].append(float(np.mean(dQ)))
    rng = np.random.default_rng(BASE+700000)
    for name, vals in per.items():
        v = np.array(vals)
        # bootstrap repova unutar k (200+200)
        boots = []
        for _ in range(1000):
            idx = np.concatenate([rng.integers(0,200,200),
                                  200+rng.integers(0,200,200)])
            boots.append(v[idx].mean())
        sd = float(v.std(ddof=1))
        out[name] = {'mean': float(v.mean()),
                     'ci': [float(np.quantile(boots,.025)),
                            float(np.quantile(boots,.975))],
                     'sd_per_rep_macro': sd,
                     'n_for_hw02': int(math.ceil((1.96*sd/0.02)**2))}
    # po k/okolini/istini DeltaS sredine
    out['dS_by'] = {}
    for k in (8,16):
        for e in ENVS:
            vals=[np.mean([eq(r,e,t,P,Q,'S1')-eq(r,e,t,P,Q,'S0')
                           for t in TRUTHS for P in ('OFF','CP')
                           for Q in ('Q0','Q1')]) for r in reps_by_k[k]]
            out['dS_by'][f'k{k}_{e}']=float(np.mean(vals))
    return out

def stratum_cells(reps_by_k, parity=None):
    """64 DeltaS i 64 DeltaP stratum-ćelije + Z stratuma."""
    dS, dP = [], []
    for k in (8,16):
        reps = [r for r in reps_by_k[k] if parity is None or r['rep']%2==parity]
        for e in ENVS:
            for t in TRUTHS:
                z = np.mean([r['cells'][e][t]['OFF_Q0_S0']['zpool']
                             for r in reps], axis=0)
                for P in ('OFF','CP'):
                    for Q in ('Q0','Q1'):
                        v = np.mean([eq(r,e,t,P,Q,'S1')-eq(r,e,t,P,Q,'S0')
                                     for r in reps])
                        dS.append({'k':k,'env':e,'truth':t,'P':P,'Q':Q,
                                   'delta':float(v),'z':z.tolist()})
                for Q in ('Q0','Q1'):
                    for S in ('S0','S1'):
                        v = np.mean([eq(r,e,t,'CP',Q,S)-eq(r,e,t,'OFF',Q,S)
                                     for r in reps])
                        dP.append({'k':k,'env':e,'truth':t,'Q':Q,'S':S,
                                   'delta':float(v),'z':z.tolist()})
    return dS, dP

def ridge_pred(Xtr,ytr,Xte):
    return M.fit_predict(np.array(Xtr),np.array(ytr),np.array(Xte),'ridge')

def support(Ztr,Zte):
    Ztr=np.array(Ztr); Zte=np.array(Zte)
    inside = np.mean((Zte>=Ztr.min(0))&(Zte<=Ztr.max(0)))
    smd = np.abs(Zte.mean(0)-Ztr.mean(0))/np.maximum(Ztr.std(0),1e-9)
    return {'frac_components_inside_train_range':float(inside),
            'max_abs_smd':float(smd.max())}

def transfer(cells, key, a, b, extra=None):
    """Train key=a test key=b, M0 f(Z); vrati MAE, pred, support."""
    tr=[c for c in cells if c[key]==a]; te=[c for c in cells if c[key]==b]
    def feats(cs, kind):
        X=[]
        for c in cs:
            row=list(c['z'])
            if kind=='M1':
                if extra=='dS':
                    row += [1.0 if c['Q']=='Q1' else 0.0,
                            1.0 if c['P']=='CP' else 0.0]
                else:
                    row += [1.0 if c['S']=='S1' else 0.0,
                            1.0 if c['Q']=='Q1' else 0.0]
            X.append(row)
        return X
    pred = ridge_pred(feats(tr,'M0'),[c['delta'] for c in tr],feats(te,'M0'))
    y=np.array([c['delta'] for c in te])
    return {'mae':float(np.mean(np.abs(pred-y))),
            'support':support([c['z'] for c in tr],[c['z'] for c in te]),
            'resid':(pred-y).tolist(),'y':y.tolist()}

def local_oos(cells, key, val, extra):
    """Leave-one-stratum-out unutar realizacije key=val, M0 i M1."""
    cs=[c for c in cells if c[key]==val]
    strata=sorted(set((c['k'],c['env'],c['truth']) for c in cs))
    res={}
    for kind in ('M0','M1'):
        resid=[]
        for st in strata:
            te=[c for c in cs if (c['k'],c['env'],c['truth'])==st]
            tr=[c for c in cs if (c['k'],c['env'],c['truth'])!=st]
            def feats(cc):
                X=[]
                for c in cc:
                    row=list(c['z'])
                    if kind=='M1':
                        if extra=='dS':
                            row+=[1.0 if c['Q']=='Q1' else 0.0,
                                  1.0 if c['P']=='CP' else 0.0]
                        else:
                            row+=[1.0 if c['S']=='S1' else 0.0,
                                  1.0 if c['Q']=='Q1' else 0.0]
                    X.append(row)
                return X
            pred=ridge_pred(feats(tr),[c['delta'] for c in tr],feats(te))
            resid.extend((pred-np.array([c['delta'] for c in te])).tolist())
        res[kind]={'mae':float(np.mean(np.abs(resid))),'resid':resid}
    return res

def local_oos_all(cells, extra):
    """Leave-one-stratum-out preko svih realizacija, M0 vs M1 (D3)."""
    strata=sorted(set((c['k'],c['env'],c['truth']) for c in cells))
    res={}
    for kind in ('M0','M1'):
        resid=[]
        for st in strata:
            te=[c for c in cells if (c['k'],c['env'],c['truth'])==st]
            tr=[c for c in cells if (c['k'],c['env'],c['truth'])!=st]
            def feats(cc):
                X=[]
                for c in cc:
                    row=list(c['z'])
                    if kind=='M1':
                        if extra=='dS':
                            row+=[1.0 if c['Q']=='Q1' else 0.0,
                                  1.0 if c['P']=='CP' else 0.0]
                        else:
                            row+=[1.0 if c['S']=='S1' else 0.0,
                                  1.0 if c['Q']=='Q1' else 0.0]
                    X.append(row)
                return X
            pred=ridge_pred(feats(tr),[c['delta'] for c in tr],feats(te))
            resid.extend((pred-np.array([c['delta'] for c in te])).tolist())
        res[kind]={'mae':float(np.mean(np.abs(resid)))}
    res['deltaMAE_M0_M1']=res['M0']['mae']-res['M1']['mae']
    return res

def criterion(cells_even, cells_odd):
    """Glavni kriterij: cross Q vs local isti rep-split."""
    def mae_transfer(tr_cells, te_cells, key, a, b):
        tr=[c for c in tr_cells if c[key]==a]
        te=[c for c in te_cells if c[key]==b]
        pred=ridge_pred([c['z'] for c in tr],[c['delta'] for c in tr],
                        [c['z'] for c in te])
        y=np.array([c['delta'] for c in te])
        return float(np.mean(np.abs(pred-y))), (pred-y).tolist(), support(
            [c['z'] for c in tr],[c['z'] for c in te])
    cross=[]; cross_resid=[]; sup=[]
    for trc,tec in ((cells_even,cells_odd),(cells_odd,cells_even)):
        for a,b in (('Q0','Q1'),('Q1','Q0')):
            m,r,sp=mae_transfer(trc,tec,'Q',a,b)
            cross.append(m); cross_resid+=r; sup.append(sp)
    local=[]; local_resid=[]
    for trc,tec in ((cells_even,cells_odd),(cells_odd,cells_even)):
        for a in ('Q0','Q1'):
            m,r,sp=mae_transfer(trc,tec,'Q',a,a)
            local.append(m); local_resid+=r
    cross_mae=float(np.mean(cross)); local_mae=float(np.mean(local))
    diff=cross_mae-local_mae
    if diff>0.05: verdict='invarijantnost_odbacena_pilot'
    elif abs(diff)<=0.02: verdict='invarijantnost_podrzana_pilot'
    else: verdict='neidentificirano_mjesovito'
    return {'cross_mae':cross_mae,'local_mae':local_mae,'diff':diff,
            'verdict_point':verdict,'cross_parts':cross,
            'local_parts':local,'support':sup,
            'cross_resid':cross_resid,'local_resid':local_resid}

def synthetic(dS_even, dS_odd):
    """Sintetičke kontrole, označene; isti Z dizajn."""
    Z=np.array([c['z'] for c in dS_even])
    mu,sd=Z.mean(0),np.maximum(Z.std(0),1e-9)
    Zs=(Z-mu)/sd
    w=np.zeros(Z.shape[1]); w[0]=1.0; w[1]=-0.5; w[2]=0.5
    w=w/np.linalg.norm(w)
    score=Zs@w
    f=0.30*np.tanh(score)
    out={}
    for case in ('one_mechanism','multi_mechanism'):
        verdicts=[]; diffs=[]
        for rep in range(20):
            rng=np.random.default_rng(BASE+800000+rep)
            halves=[]
            for base_cells in (dS_even,dS_odd):
                cells=[]
                for i,c in enumerate(base_cells):
                    inter=0.0
                    if case=='multi_mechanism':
                        inter=(0.5 if c['Q']=='Q1' else -0.5)*0.30*np.sign(score[i] if score[i]!=0 else 1)
                    delta=f[i]+inter+rng.normal(0,0.05)
                    cells.append({**c,'delta':float(delta)})
                halves.append(cells)
            cr=criterion(halves[0],halves[1])
            verdicts.append(cr['verdict_point']); diffs.append(cr['diff'])
        from collections import Counter
        out[case]={'verdict_counts':dict(Counter(verdicts)),
                   'diff_mean':float(np.mean(diffs)),
                   'diff_range':[float(min(diffs)),float(max(diffs))],
                   'synthetic':True}
    return out

def main():
    quick='--quick' in sys.argv
    reps_n=10 if quick else REPS
    print('CT-13 Rev D pilot, stvarno, prijedlog nije kanon'
          +(' [QUICK]' if quick else ''),flush=True)
    reps_by_k={}
    for k in (8,16):
        cache=f'{HERE}/cache_k{k}.json'; reps=[]
        if os.path.exists(cache) and not quick:
            reps=json.load(open(cache)); print(f'k={k} cache {len(reps)}',flush=True)
        done={r['rep'] for r in reps}
        todo=[r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N','4'))) as p:
                step=2 if quick else 10
                for s in range(0,len(todo),step):
                    reps.extend(p.map(M.run_rep,[(k,r) for r in todo[s:s+step]]))
                    reps.sort(key=lambda r:r['rep'])
                    if not quick:
                        json.dump(M.CT8.sanitize(reps),open(cache,'w'))
                    print(f'k={k} {len(reps)}/{reps_n}',flush=True)
        reps_by_k[k]=[r for r in reps if r['rep']<reps_n]

    results={'design':{'reps_per_k':reps_n,'base':BASE,
                       'znames_pool':M.ZPOOL}}
    results['D1_contrasts']=contrasts(reps_by_k) if not quick else {}
    dS,dP=stratum_cells(reps_by_k)
    dS_even,_=stratum_cells(reps_by_k,0)
    dS_odd,_=stratum_cells(reps_by_k,1)
    crit=criterion(dS_even,dS_odd)
    # bootstrap CI diff: resampling stratuma na rezidualima (bez refita)
    rng=np.random.default_rng(BASE+710000)
    # cross resid po ćeliji (64) i local resid aproksimacija iz local_oos
    cross_resid=np.abs(np.array(crit['cross_resid']))
    local_resid=np.abs(np.array(crit['local_resid']))
    boots=[]
    for _ in range(1000):
        idx=rng.integers(0,len(cross_resid),len(cross_resid))
        boots.append(cross_resid[idx].mean()-local_resid[idx].mean())
    crit['diff_ci_no_refit']=[float(np.quantile(boots,.025)),
                              float(np.quantile(boots,.975))]
    if crit['diff']>0.05 and crit['diff_ci_no_refit'][0]>0:
        crit['verdict']='invarijantnost_odbacena_pilot'
    elif abs(crit['diff'])<=0.02 and crit['diff_ci_no_refit'][0]>=-0.02 and crit['diff_ci_no_refit'][1]<=0.02:
        crit['verdict']='invarijantnost_podrzana_pilot'
    else:
        crit['verdict']='neidentificirano_mjesovito'
    crit={k:v for k,v in crit.items() if k not in ('cross_resid','local_resid')}
    results['D2_D3_deltaS_criterion']=crit
    results['D3_local_M0_M1_deltaS']=local_oos_all(dS,'dS')
    results['D3_local_M0_M1_deltaP']=local_oos_all(dP,'dP')
    # DeltaP cross S
    _,dP_even=stratum_cells(reps_by_k,0); _,dP_odd=stratum_cells(reps_by_k,1)
    def mae_tr(trc,tec,a,b):
        tr=[c for c in trc if c['S']==a]; te=[c for c in tec if c['S']==b]
        pred=ridge_pred([c['z'] for c in tr],[c['delta'] for c in tr],[c['z'] for c in te])
        return float(np.mean(np.abs(pred-np.array([c['delta'] for c in te]))))
    cross_p=np.mean([mae_tr(a,b,x,y) for a,b in ((dP_even,dP_odd),(dP_odd,dP_even)) for x,y in (('S0','S1'),('S1','S0'))])
    local_p=np.mean([mae_tr(a,b,x,x) for a,b in ((dP_even,dP_odd),(dP_odd,dP_even)) for x in ('S0','S1')])
    results['D2_deltaP_cross_S']={'cross_mae':float(cross_p),
        'local_mae':float(local_p),'diff':float(cross_p-local_p)}
    # D4 negativne kontrole
    rngp=np.random.default_rng(BASE+720000)
    perm_halves=[]
    for base_cells in (dS_even,dS_odd):
        perm=[dict(c) for c in base_cells]
        qs=[c['Q'] for c in perm]; rngp.shuffle(qs)
        for c,q in zip(perm,qs): c['Q']=q
        perm_halves.append(perm)
    crit_perm=criterion(perm_halves[0],perm_halves[1])
    # bez Z: predikcija sredinom train
    def no_z(cells,key,a,b):
        tr=[c['delta'] for c in cells if c[key]==a]
        te=[c['delta'] for c in cells if c[key]==b]
        return float(np.mean(np.abs(np.mean(tr)-np.array(te))))
    # score-blind strukturni DeltaP Q1 S1
    sb=[eq(r,e,t,'CP','Q1','S1')-eq(r,e,t,'OFF','Q1','S1')
        for k in (8,16) for r in reps_by_k[k] for e in ENVS for t in TRUTHS]
    results['D4_negative_controls']={
        'permuted_Q_diff':crit_perm['diff'],
        'permuted_Q_verdict':crit_perm['verdict_point'],
        'score_blind_deltaP_Q1S1_mean':float(np.mean(sb)),
        'score_blind_max_abs':float(np.max(np.abs(sb))),
        'placebo_identical_selectors':0.0,
        'no_Z_cross_mae_deltaS':(no_z(dS,'Q','Q0','Q1')+no_z(dS,'Q','Q1','Q0'))/2,
        'leakage_note':'cross-transfer isti stratumi train/test razlicite Q realizacije; lokalni OOS cijeli stratum vani'}
    results['synthetic_controls']=synthetic(dS_even,dS_odd)
    # sekundarno OLD/NEW i istine cross (deskriptivno)
    sec={}
    for e in ENVS:
        sec[f'env_{e}_diff']=criterion(
            [c for c in dS_even if c['env']==e],
            [c for c in dS_odd if c['env']==e])['diff']
    for t in TRUTHS:
        sec[f'truth_{t}_diff']=criterion(
            [c for c in dS_even if c['truth']==t],
            [c for c in dS_odd if c['truth']==t])['diff']
    results['D2_secondary_diff']=sec
    print(json.dumps(results,indent=1,ensure_ascii=False),flush=True)
    if not quick:
        json.dump(results,open(f'{HERE}/rezultati_ct13_revd_pilot.json','w'),
                  indent=1,ensure_ascii=False)
        with open(f'{HERE}/rezultati_ct13_revd_pilot.txt','w') as fh:
            fh.write(json.dumps(results,indent=1,ensure_ascii=False))

if __name__=='__main__':
    main()
