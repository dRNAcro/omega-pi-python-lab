#!/usr/bin/env python3
"""
CT-15A prior replacement pilot, kontekst AR185.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
DIZAJN ZAKLJUCAN PRIJE IZVEDBE:
200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi BASE=2026149000,
primarne AND2/XOR2/ANDOR4/ORAND4 + zidne AND3/AND4/MAJ3/ANDOR3,
OLD/NEW, identicni generirani poolovi za sve priore, isti
informacijski budzet: svi signali samo iz train skupa (200 oznaka),
bez EQ tijekom konstrukcije, equiv samo evaluacija.
Selektor S1 proxy RA primarno, S0/ONE sekundarno bez tuninga.
Q eps=0.02 po prior-scoreu primarno.
PRIORI (score=errA+kazna, kvantilno izjednacavanje raspodjele kazne s
0.10*CP po poolu bez EQ za ENV/SPLIT (quick provjera otkrila
medijansko skaliranje eksplodira rep kazne; popravak prije pune
izvedbe, kriteriji nepromijenjeni)):
 CP CorrPen; ENV train-reweighted ENV-ROBUST: isti train primjeri
 reponderirani u 4 okoline beta {-2,-0.67,0.67,2} po slaganju
 prosjeka spurious varijabli s oznakom, R=varijanca ponderiranog
 err (bez dodatnih 160 okolinskih primjera izvornog ENV testa,
 radi jednakog budzeta; quick random-quarter verzija bila je sum
 i zamijenjena prije pune izvedbe);
 OFF score-blind errA; MATCHED permutirani CP unutar tocnih errA
 stratuma; NULL globalno permutirani CP; SPLIT novi kandidat
 |err_h1-err_h2| seeded split-half, nije deterministicka funkcija
 errA; SIZE 0.01*size.
Primarni Delta_CP-ALT = selCP-selALT makro jednake tezine svih
8 istina, OLD/NEW odvojeno, joint-rep bootstrap B=10000, Holm
obitelj 12 (6 alternativa x 2 okoline). Grupe primarna/zidna
sekundarno. Koherentna dekompozicija po stratumu:
sel = access - selloss, access=P(equiv u Q), selloss=access-sel;
Delta = Delta_access - Delta_selloss.
Ekvivalencija CI95 potpuno unutar [-0.05,+0.05]; materijalnost
|Delta|>=0.05 i CI95 iskljucuje 0. Bez naknadnog pomicanja.
Presuda zamjenjivosti informacije u aparatu, ne univerzalna
nezamjenjivost.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/hatch/workspace/proactivity/ct14-pilot')
import test_ct14_pilot as C14
BASE=2026149000; REPS=200; B_BOOT=10000
C14.BASE=BASE; C14.M.BASE=BASE; C14.M.CT13.BASE=BASE
CT10,CT11,CT13,PILOT,CT8=C14.CT10,C14.CT11,C14.CT13,C14.PILOT,C14.CT8
HERE=os.path.dirname(os.path.abspath(__file__))
PRIMARY=C14.PRIMARY; WALL=C14.WALL; TRUTHS=C14.TRUTHS; ENVS=C14.ENVS
PRIORS=['CP','ENV','OFF','MATCHED','NULL','SPLIT','SIZE']
ALTS=[p for p in PRIORS if p!='CP']

def lam_match(pen, cp):
    med=float(np.median(pen)); target=float(np.median(0.10*cp))
    return target/med if med>0 else 0.0
def quantile_match(raw, cp):
    order=np.argsort(raw,kind='stable'); ranks=np.empty(len(raw),int); ranks[order]=np.arange(len(raw))
    return np.sort(0.10*cp)[ranks]

def run_cell(k,rep,truth,env,draws):
    nc=CT10.TRUTHS[truth][0]
    d,envB,Xtr,ytr,evals,decoy=CT10.dataset(k,truth,env,draws)
    acorr=CT11.acorr_of(d,nc+k); beam=CT13.BEAMS[k]
    lg=C14.light_gen(k,d,truth,acorr,beam); raw=lg.pop('_raw')
    cand=C14.build_full_from_raw(k,d,envB,truth,acorr,raw)
    arr=PILOT.cand_arrays(cand); errA,cp,size=arr['errA'],arr['cp'],arr['size']
    equiv=arr['equiv']>0.5; seq=np.array([c['seq'] for c in cand]); n=len(cand)
    pool=CT8.BitPool(cand,nc+k); pred_w=pool.pred_words(Xtr)
    pred=CT8.pred_bool(pred_w,len(ytr)); wrong=(pred!=ytr[None,:])
    ti=TRUTHS.index(truth); ei=ENVS.index(env)
    rng=np.random.default_rng(BASE+700000+10000*k+100*rep+10*ti+ei)
    perm=rng.permutation(len(ytr))
    spur_mean=Xtr[:,nc:].mean(axis=1); agree=(2*spur_mean-1)*(2*ytr-1)
    P=[]
    for beta in (-2.0,-0.67,0.67,2.0):
        w=np.exp(beta*agree); w=w/w.sum(); P.append(wrong@w)
    P=np.array(P).T
    R=((P-P.mean(axis=1,keepdims=True))**2).mean(axis=1)
    halves=np.array_split(perm,2)
    D=np.abs(wrong[:,halves[0]].mean(axis=1)-wrong[:,halves[1]].mean(axis=1))
    cp_null=cp[rng.permutation(n)]
    cp_mat=cp.copy()
    for v in np.unique(errA):
        idx=np.where(errA==v)[0]
        if len(idx)>1: cp_mat[idx]=cp[idx[rng.permutation(len(idx))]]
    pens={'CP':0.10*cp,'ENV':quantile_match(R,cp),'OFF':np.zeros(n),
          'MATCHED':0.10*cp_mat,'NULL':0.10*cp_null,
          'SPLIT':quantile_match(D,cp),'SIZE':0.01*size}
    out={'G':lg['G'],'pool_n':n,'pool_equiv':float(equiv.any()),
         'lam_ENV':float(lam_match(R,cp)),'lam_SPLIT':float(lam_match(D,cp)),
         'corr_SPLIT_errA':float(np.corrcoef(D,errA)[0,1]) if D.std()>0 else 0.0,
         'corr_ENV_errA':float(np.corrcoef(R,errA)[0,1]) if R.std()>0 else 0.0,
         'corr_CP_errA':float(np.corrcoef(cp,errA)[0,1]) if cp.std()>0 else 0.0}
    for Pname in PRIORS:
        sc=errA+pens[Pname]; leader=int(np.lexsort((seq,sc))[0])
        q=np.where(sc<=sc[leader]+0.02)[0]
        out[f'{Pname}_Qsize']=int(len(q)); out[f'{Pname}_access']=float(equiv[q].any())
        j0=int(q[np.lexsort((seq[q],size[q],errA[q]))[0]])
        j1=C14.select_s1(q,errA,size,seq,pred_w,ytr)
        u=errA+0.01*size; jo=int(q[np.lexsort((seq[q],size[q],u[q]))[0]])
        out[f'{Pname}_S1']=float(equiv[j1]); out[f'{Pname}_S0']=float(equiv[j0]); out[f'{Pname}_ONE']=float(equiv[jo])
        out[f'{Pname}_selloss']=out[f'{Pname}_access']-out[f'{Pname}_S1']
    return out

def run_rep(args):
    k,rep=args; draws={nc:CT10.base_draws(k,rep,nc,BASE) for nc in (2,3,4)}
    return {'k':k,'rep':rep,'cells':{e:{t:run_cell(k,rep,t,e,draws[CT10.TRUTHS[t][0]]) for t in TRUTHS} for e in ENVS}}

def keys_for(env,group):
    ts=PRIMARY if group=='primary' else WALL if group=='wall' else TRUTHS
    return [(k,env,t) for k in (8,16) for t in ts]
def get(reps,key,f):
    k,e,t=key; return np.array([r['cells'][e][t][f] for r in reps[k]],float)
def boot_macro(reps,keys,func,B,rng):
    vals={key:func(key) for key in keys}; n=len(next(iter(vals.values())))
    est=float(np.mean([vals[key].mean() for key in keys])); boots=np.zeros(B)
    for k in (8,16):
        ks=[key for key in keys if key[0]==k]
        if not ks: continue
        M=np.array([vals[key] for key in ks])  # strata x reps
        idx=rng.integers(0,n,size=(B,n))
        # mean over reps per stratum via counts
        boots += (M[:,idx].mean(axis=2).sum(axis=0))/len(keys)
    return est,[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))],boots
def holm(p):
    p=np.array(p); m=len(p); o=np.argsort(p); adj=np.empty(m); run=0
    for i,idx in enumerate(o): run=max(run,(m-i)*p[idx]); adj[idx]=min(1,run)
    return adj

def main():
    global REPS; quick='--quick' in sys.argv; reps_n=4 if quick else REPS; B=200 if quick else B_BOOT
    print('CT-15A pilot AR185 stvarno prijedlog nije kanon'+(' [QUICK]' if quick else ''),flush=True)
    reps={}
    for k in (8,16):
        cache=f'{HERE}/cache_k{k}.json'; rec=[]
        if os.path.exists(cache) and not quick: rec=json.load(open(cache)); print(k,'cache',len(rec))
        done={r['rep'] for r in rec}; todo=[r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N','4'))) as p:
                step=2 if quick else 10
                for s in range(0,len(todo),step):
                    rec.extend(p.map(run_rep,[(k,r) for r in todo[s:s+step]])); rec.sort(key=lambda r:r['rep'])
                    if not quick: json.dump(rec,open(cache,'w'))
                    print(k,len(rec),'/',reps_n,flush=True)
        reps[k]=[r for r in rec if r['rep']<reps_n]
    rng=np.random.default_rng(BASE+777000); res={'design':{'reps':reps_n,'base':BASE,'B':B,'priors':PRIORS}}
    # sel/access by env/group/prior S1
    for env in ENVS:
        for group in ('all','primary','wall'):
            ks=keys_for(env,group)
            for Pname in PRIORS:
                for fld in ('S1','access','selloss'):
                    est,ci,_=boot_macro(reps,ks,lambda key,P=Pname,f=fld:get(reps,key,f'{P}_{f}'),B,rng)
                    res[f'{env}_{group}_{Pname}_{fld}']={'est':est,'ci95':ci}
            print(env,group,{P:round(res[f'{env}_{group}_{P}_S1']['est'],4) for P in PRIORS},flush=True)
    # primary contrasts all, Holm 12
    pvals=[]; contr={}
    for env in ENVS:
        ks=keys_for(env,'all')
        for alt in ALTS:
            est,ci,boots=boot_macro(reps,ks,lambda key,a=alt:get(reps,key,'CP_S1')-get(reps,key,f'{a}_S1'),B,rng)
            dacc,ciacc,_=boot_macro(reps,ks,lambda key,a=alt:get(reps,key,'CP_access')-get(reps,key,f'{a}_access'),B,rng)
            dloss,ciloss,_=boot_macro(reps,ks,lambda key,a=alt:get(reps,key,'CP_selloss')-get(reps,key,f'{a}_selloss'),B,rng)
            p=max(2*min((boots<=0).mean(),(boots>=0).mean()),1/B); pvals.append(p)
            contr[f'{env}_{alt}']={'delta':est,'ci95':ci,'d_access':dacc,'d_access_ci95':ciacc,'d_selloss':dloss,'d_selloss_ci95':ciloss,'p':float(p),
              'equiv':bool(ci[0]>=-0.05 and ci[1]<=0.05),'material':bool(abs(est)>=0.05 and (ci[0]>0 or ci[1]<0))}
    adj=holm(pvals)
    for i,key in enumerate(contr): contr[key]['holm_p']=float(adj[i]); print(key,{kk:(round(vv,4) if isinstance(vv,float) else vv) for kk,vv in contr[key].items() if kk not in ('d_access_ci95','d_selloss_ci95')},flush=True)
    res['contrasts_primary_all']=contr
    # secondary groups + selectors
    for env in ENVS:
        for group in ('primary','wall'):
            ks=keys_for(env,group)
            for alt in ALTS:
                est,ci,_=boot_macro(reps,ks,lambda key,a=alt:get(reps,key,'CP_S1')-get(reps,key,f'{a}_S1'),B,rng)
                res[f'delta_{env}_{group}_{alt}']={'est':est,'ci95':ci,'equiv':bool(ci[0]>=-0.05 and ci[1]<=0.05)}
                print('sec',env,group,alt,round(est,4),[round(x,4) for x in ci],flush=True)
    for sel in ('S0','ONE'):
        for env in ENVS:
            ks=keys_for(env,'all')
            for Pname in PRIORS:
                est,ci,_=boot_macro(reps,ks,lambda key,P=Pname,s=sel:get(reps,key,f'{P}_{s}'),B,rng)
                res[f'{env}_all_{Pname}_{sel}']={'est':est,'ci95':ci}
            print(env,sel,{P:round(res[f'{env}_all_{P}_{sel}']['est'],4) for P in PRIORS},flush=True)
    for fld in ('G','pool_equiv','lam_ENV','lam_SPLIT','corr_SPLIT_errA','corr_ENV_errA','corr_CP_errA'):
        res[fld+'_makro']=float(np.mean([get(reps,(k,e,t),fld).mean() for k in (8,16) for e in ENVS for t in TRUTHS])); print(fld,res[fld+'_makro'])
    chk=run_rep((8,0)); res['determinism']=bool(chk['cells']==reps[8][0]['cells']); print('determinism',res['determinism'])
    if not quick: json.dump(res,open(f'{HERE}/rezultati_ct15a_pilot.json','w'),indent=1)
    print('DONE')
if __name__=='__main__': main()
