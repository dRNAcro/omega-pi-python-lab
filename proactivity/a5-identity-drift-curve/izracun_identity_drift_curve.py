#!/usr/bin/env python3
"""
Identity Drift Curve (A5) - STVARNA analiza postojecih
stvarno izvedenih odluka, PRIJEDLOG, nije kanon.
2026-12-15. Copilot AR116: prije pune Lean-I integracije
napraviti I(W) kroz W67.5,70,72.5,75,77.5,80,82.5.
Ako je krivulja glatka, Lean-I ima temelj; ako postoje
skokovi/zamjene jezgri, graditi oko klasa identiteta.

Podaci: cache_identity_k8/k16.json iz testa identiteta,
200 ponavljanja po k, k8 BEAM128 / k16 BEAM512, CORR4,
referenca W50, eps-kvorum eps=0.02. Search je u tom testu
stvarno ponovno izveden po ponavljanju; ovdje se ne radi
novi search niti modeliranje, nego se iz sirovih odluka
racuna drift krivulja i trajektorije po ponavljanju.
I(W)=Jaccard(Qmask(W),Qmask(W50)) kao prije. Sekundarno:
I_expr, leader_exact, RC_expr (referentni izraz vodje u
Qexpr(W)), delta_ref<=eps, |Q|, CF/ekviv samo usporedba.

KRITERIJI (zapisani prije pokretanja ovog izracuna, po k):
1) AGREGATNA GLATKOCA: podrzana ako su sve susjedne
   srednje promjene DeltaI <= 0, bootstrap 95% CI gornja
   granica svake <= 0.01, i nijedan susjedni pad sredine
   nije > 0.25 (nema jedne litice koja nosi cijeli drift).
2) INDIVIDUALNA GLATKOCA: opisno + prag: udio
   ponavljanja s monotonim ne-rastucim I(W) i udio bez
   ijednog susjednog |DeltaI|>0.25. Ako je agregat gladak,
   ali <50% trajektorija nema veliki skok, zakljucak je
   "glatka sredina, skokovite pojedinacne trajektorije".
3) ZAMJENA JEZGRE: klasa vodje po celiji:
   A=isti izraz kao referenca, B=ekvivalentan drugi izraz,
   C=neekvivalentan s obje uzrocne varijable,
   D=neekvivalentan bez obje uzrocne.
   Broje se prijelazi klasa medu susjednim W, povratci
   A nakon gubitka A, i broj razlicitih vodja po
   ponavljanju. Zamjena je "cista" ako vecina gubitaka A
   ide u jednu klasu i povrataka A ima <5% ponavljanja.
4) Fit opisno: logisticka I(W)=L/(1+exp((W-W50)/s)) na
   sredinama (3 parametra, 7 tocaka) + RMSE; nije kriterij
   zakona jer je ista data kao test identiteta.
Post-hoc dijagnostika (oznacena, nije kriterij):
lokalni Jaccard Qmask/Qexpr medu susjednim W i udio
istog vodje/maske medu susjednim W.
Bootstrap upareni preko ponavljanja, 10000, fiksni seed.
Ograde: isti CRN/data kao test identiteta (nije svjeza
potvrda); I je prakticki preciznost/dilucija jer je
|Qref|~1; RCmask se ne koristi kao dokaz identiteta
(artefakt maske), RC_expr je sekundarna mjera; jedna os
CORR=4; beam raste s k; dizajner dao okolinu/gramatiku.
"""
import json, os
import numpy as np
from scipy.optimize import curve_fit

GRID=[67.5,70,72.5,75,77.5,80,82.5]
SRC='/home/hatch/workspace/proactivity/a5-identity-rc'
HERE=os.path.dirname(os.path.abspath(__file__))
B=10000

def nm(a): return f'W{int(a) if float(a).is_integer() else a}C4'
def ci(x): return [float(np.percentile(x,2.5)),float(np.percentile(x,97.5))]
def boot(mat,seed):
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,mat.shape[1],size=(B,mat.shape[1]))
    return mat[:,idx].mean(axis=2)
def logistic(W,L,W50,s): return L/(1+np.exp((W-W50)/s))

def analyze(k):
    reps=json.load(open(f'{SRC}/cache_identity_k{k}.json'))
    assert len(reps)==200
    # derived RC_expr: ref leader expression present in Qexpr(W)
    for r in reps:
        ref_expr=r['W50C4']['leader']
        for a in GRID:
            c=r[nm(a)]; c['RC_expr']=float(ref_expr in set(c['qexpr']))
            c['delta_eps']=float(c['delta_ref']<=0.02)
    keys=['I','I_expr','leader_exact','RC_expr','delta_eps','Q','cf']
    mats={key:np.array([[float(r[nm(a)][key]) for r in reps] for a in GRID]) for key in keys}
    mats['equiv']=np.array([[float(r[nm(a)]['equiv']) for r in reps] for a in GRID])
    boots={key:boot(mats[key],20261260+k) for key in mats}
    cells={}
    for i,a in enumerate(GRID):
        cells[str(a)]={key:{'mean':float(mats[key][i].mean()),'ci':ci(boots[key][i])} for key in mats}
        cells[str(a)]['equiv_n']=int(mats['equiv'][i].sum())
        cells[str(a)]['I_median']=float(np.median(mats['I'][i]))
        cells[str(a)]['I_q1_q3']=[float(np.percentile(mats['I'][i],25)),float(np.percentile(mats['I'][i],75))]
    # adjacent paired deltas I
    dI=np.diff(mats['I'],axis=0)
    bdI=boot(dI,20261270+k)
    deltas=[]
    for i in range(len(GRID)-1):
        deltas.append({'from':GRID[i],'to':GRID[i+1],'mean':float(dI[i].mean()),'ci':ci(bdI[i]),
                       'median':float(np.median(dI[i])),
                       'frac_drop_gt_025':float((dI[i]<-0.25).mean()),
                       'frac_rise_gt_005':float((dI[i]>0.05).mean()),
                       'frac_same':float((np.abs(dI[i])<1e-12).mean())})
    agg_smooth=all(d['mean']<=0 and d['ci'][1]<=0.01 and d['mean']>=-0.25 for d in deltas)
    mono=np.all(dI<=1e-12,axis=0)
    no_big=np.all(np.abs(dI)<=0.25,axis=0)
    maxdrop=np.max(-dI,axis=0)
    traj={'monotone_frac':float(mono.mean()),'no_big_jump_frac':float(no_big.mean()),
          'any_rise_frac':float(np.any(dI>1e-12,axis=0).mean()),
          'max_drop_median':float(np.median(maxdrop)),
          'max_drop_q90':float(np.percentile(maxdrop,90)),
          'total_drift_mean':float((mats['I'][-1]-mats['I'][0]).mean()),
          'total_drift_median':float(np.median(mats['I'][-1]-mats['I'][0]))}
    # leader classes and transitions
    def klass(c):
        if c['leader_exact']: return 'A_same_expr'
        if c['equiv']: return 'B_equiv_other'
        if c['both_causal']: return 'C_nonequiv_both_causal'
        return 'D_nonequiv_other'
    classes=[[klass(r[nm(a)]) for a in GRID] for r in reps]
    class_frac={str(a):{cl:float(np.mean([classes[i][j]==cl for i in range(200)]))
                         for cl in ['A_same_expr','B_equiv_other','C_nonequiv_both_causal','D_nonequiv_other']}
                for j,a in enumerate(GRID)}
    trans={}
    returns=0; losses=0; loss_dest={}
    distinct_leaders=[]; distinct_classes=[]
    for i,r in enumerate(reps):
        seq=classes[i]; distinct_classes.append(len(set(seq)))
        distinct_leaders.append(len({r[nm(a)]['leader'] for a in GRID}))
        lost=False; returned=False
        for j in range(len(GRID)-1):
            key=f'{seq[j]}->{seq[j+1]}'; trans[key]=trans.get(key,0)+1
            if seq[j]=='A_same_expr' and seq[j+1]!='A_same_expr':
                losses+=1; loss_dest[seq[j+1]]=loss_dest.get(seq[j+1],0)+1; lost=True
            if lost and seq[j+1]=='A_same_expr': returned=True
        returns+=returned
    # second differences of mean (curvature / kink check)
    meanI=mats['I'].mean(axis=1)
    second=np.diff(meanI,2)
    # logistic fit descriptive
    try:
        p,_=curve_fit(logistic,np.array(GRID),meanI,p0=[0.8,70,3],maxfev=20000)
        pred=logistic(np.array(GRID),*p); rmse=float(np.sqrt(np.mean((meanI-pred)**2)))
        fit={'L':float(p[0]),'W50':float(p[1]),'s':float(p[2]),'rmse':rmse}
    except Exception as e:
        fit={'error':str(e)}
    # replication checks known cells
    checks={}
    for a,exp in [(67.5,(0.872,172) if k==8 else (0.656,129)),
                  (75,(0.488,92) if k==8 else (0.156,26)),
                  (82.5,(0.123,17) if k==8 else (0.031,0))]:
        c=cells[str(a)]; checks[str(a)]={'cf':round(c['cf']['mean'],3),'equiv_n':c['equiv_n'],'expected':exp,
                                        'ok':round(c['cf']['mean'],3)==exp[0] and c['equiv_n']==exp[1]}
    assert all(v['ok'] for v in checks.values()),checks
    local=[]
    for a,b in zip(GRID,GRID[1:]):
        jm=[];je=[];lead=[];lmask=[]
        for r in reps:
            A=set(r[nm(a)]['qmask']);Bm=set(r[nm(b)]['qmask']);jm.append(len(A&Bm)/len(A|Bm))
            A=set(r[nm(a)]['qexpr']);Bm=set(r[nm(b)]['qexpr']);je.append(len(A&Bm)/len(A|Bm))
            lead.append(r[nm(a)]['leader']==r[nm(b)]['leader'])
            lmask.append(r[nm(a)]['leader_mask']==r[nm(b)]['leader_mask'])
        local.append({'from':a,'to':b,'jaccard_mask_mean':float(np.mean(jm)),
                      'jaccard_mask_median':float(np.median(jm)),
                      'jaccard_expr_mean':float(np.mean(je)),
                      'leader_same_frac':float(np.mean(lead)),
                      'leader_mask_same_frac':float(np.mean(lmask))})
    clean_replacement=(returns/200<0.05 and losses>0 and max(loss_dest.values())/losses>=0.5)
    return {'k':k,'beam':128 if k==8 else 512,'grid':GRID,'cells':cells,'deltas_I':deltas,
            'aggregate_smooth':bool(agg_smooth),'trajectories':traj,
            'class_frac':class_frac,'transitions':dict(sorted(trans.items(),key=lambda x:-x[1])),
            'losses_A_events':losses,'loss_destinations':loss_dest,
            'return_A_after_loss_frac':returns/200,
            'distinct_leaders_median':float(np.median(distinct_leaders)),
            'distinct_leaders_mean':float(np.mean(distinct_leaders)),
            'distinct_classes_median':float(np.median(distinct_classes)),
            'second_differences_mean_I':[float(x) for x in second],
            'logistic_fit_descriptive':fit,'replication_checks':checks,
            'clean_replacement':bool(clean_replacement),'local_drift_posthoc':local}

def main():
    out={str(k):analyze(k) for k in [8,16]}
    for k,res in out.items():
        print(f"\n=== k={k} BEAM={res['beam']} ===")
        print('  W      I [CI]              I_med  Iexpr leadEx RCexpr dEps   |Q|    CF ekviv')
        for a in GRID:
            c=res['cells'][str(a)]
            print(f"  {a:4g} {c['I']['mean']:.3f} [{c['I']['ci'][0]:.3f},{c['I']['ci'][1]:.3f}] "
                  f"{c['I_median']:.3f} {c['I_expr']['mean']:.3f} {c['leader_exact']['mean']:.3f} "
                  f"{c['RC_expr']['mean']:.3f} {c['delta_eps']['mean']:.3f} {c['Q']['mean']:6.1f} "
                  f"{c['cf']['mean']:.3f} {c['equiv_n']}")
        print('  DeltaI susjedni:')
        for d in res['deltas_I']:
            print(f"    {d['from']:g}->{d['to']:g}: {d['mean']:+.3f} CI[{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}] "
                  f"med{d['median']:+.3f} pad>0.25 {d['frac_drop_gt_025']:.3f} rast>0.05 {d['frac_rise_gt_005']:.3f} isto {d['frac_same']:.3f}")
        print('  Agregat gladak:',res['aggregate_smooth'],'trajektorije:',res['trajectories'])
        print('  Klase vodje:')
        for a in GRID: print('   ',a,res['class_frac'][str(a)])
        print('  Prijelazi:',res['transitions'])
        print('  Gubici A:',res['losses_A_events'],res['loss_destinations'],
              'povratak A udio',res['return_A_after_loss_frac'],
              'razlicitih vodja medijan',res['distinct_leaders_median'],
              'klasa medijan',res['distinct_classes_median'],'cista zamjena',res['clean_replacement'])
        print('  Lokalni drift post-hoc:',res['local_drift_posthoc'])
        print('  Druge razlike sredine I:',[round(x,3) for x in res['second_differences_mean_I']])
        print('  Logisticki fit opisno:',res['logistic_fit_descriptive'])
        print('  Replikacije:',res['replication_checks'])
    json.dump(out,open(f'{HERE}/rezultati_identity_drift_curve.json','w'),indent=1)
if __name__=='__main__': main()
