#!/usr/bin/env python3
"""
Strukturirani null N0/N1/N2 (LI-5 nastavak) - STVARNO,
PRIJEDLOG, nije kanon. 2026-12-15.
Copilot AR120: forma prezivljava, sadrzaj ne, score raste;
obavezan strukturirani null, kriterij Real > N0, Real > N1,
Real > N2 na oba k, inace forma moze biti artefakt.
Protokol nije definirao metriku ni tocnu konstrukciju
nullova; operacionalizacija zakljucana PRIJE pokretanja:
  Aparat/CRN isti kao test identiteta/LI-3/LI-4/LI-5:
  200 ponavljanja po k, k=8 BEAM=128 / k=16 BEAM=512,
  CORR=4, search stvarno ponovno izveden po ponavljanju,
  selekcija stvarno izvedena za svaki null (osim N0 gdje
  se evaluira randomizirani vodja). Celije W75 (prijelaz)
  i W85 (kolaps, primarna); W50 real referenca forme.
  N0 random sadrzaj, ista forma: stvarni vodja, stablo/
    operatori/negacije/velicina ocuvani, identiteti
    varijabli randomizirani uniformno (50 izvucaja po
    ponavljanju, prosjek), evaluiran u stvarnoj okolini.
    Pitanje: prezivljava li score bez sadrzaja?
  N1 random forma, statistika ocuvana: svaki stupac
    druge okoline neovisno permutiran po retcima
    (marginale svih varijabli i oznaka ocuvane, zajednicka
    organizacijska struktura unistena), selekcija ponovno.
    Pitanje: ostaje li LI-5 forma bez strukture?
  N2 permutirana forma: identiteti varijabli druge
    okoline permutirani kao cjeline (zajednicka struktura,
    broj relacija, gustoca i margniale tocno ocuvani,
    raspored/identitet promijenjen), selekcija ponovno.
    Pitanje: je li vazan bas raspored ili kolicina
    strukture?
  Primarni endpoint (Copilot Real>null): prednost scorea
  stvarnog vodje, adv = score_null - score_real (veci =
  real bolji; za N0 score randomiziranog vodje).
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated 196/197;
  real W75 CF/ekviv/accept(Q<=2) 0.488/92/38 i
  0.156/26/1; W85 0.071/6/2 i 0.032/0/0.
  PRIMARNO W85: Real > N0 i Real > N1 i Real > N2 na
  oba k ako je svaka adv >= 0.02 (eps margina) i donja
  granica uparenog bootstrap 95% CI (10000) > 0.
  Tada forma nije artefakt po ovom kriteriju. Ako bilo
  koji null ne padne na bilo kojem k, kriterij NIJE
  ispunjen i taj null objasnjava formu.
  Sekundarno W75 isti kriterij; forma: |leader_size-4|,
  mean_member_size, udio size=4, |Q|; sadrzaj: CF, ekviv,
  causal_literal_share. Holm korekcija bootstrap p
  vrijednosti primarnih 6 usporedbi opisno uz CI.
Ograde unaprijed: N0/N1/N2 operacionalizacije dizajnera;
ista data/CRN (nije svjeza potvrda); jedna os CORR=4;
beam raste s k; okolinu/gramatiku dao dizajner; N2 po
konstrukciji cuva zajednicku strukturu pa jednakost s
real znaci da je forma svojstvo strukture/gramatike,
ne specificnog identiteta/rasporeda.
"""
import json, os, random, sys
import numpy as np
from multiprocessing import Pool
for _p in ('a5-identity-rc','a5-ablation-w675-w85','a5-coverage-scaling','a5-cf-multi','a5-adversarial','a5-q-gate','a5-retention'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
from test_a5_coverage_scaling import gen_data
from test_a5_q_gate import BEAMS

REPS=200; CELLS=[75,85]; N0_DRAWS=50
HERE=os.path.dirname(os.path.abspath(__file__))
REPL={8:{'gen':196,75:(0.488,92,38),85:(0.071,6,2)},
      16:{'gen':197,75:(0.156,26,1),85:(0.032,0,0)}}

def shuffle_mask(m,n,rng):
    bits=[(m>>i)&1 for i in range(n)]; rng.shuffle(bits)
    out=0
    for i,b in enumerate(bits):
        if b: out|=1<<i
    return out

def n1_env(env,seed):
    lit,ym,full,n=env; rng=random.Random(seed)
    return ([shuffle_mask(m,n,rng) for m in lit],ym,full,n)

def n2_env(env,seed):
    lit,ym,full,n=env; rng=random.Random(seed)
    perm=list(range(len(lit))); rng.shuffle(perm)
    return ([lit[perm[v]] for v in range(len(lit))],ym,full,n)

def randomize_expr(e,k,rng):
    if e[0]=='lit': return ('lit',rng.randrange(2+k),e[2])
    if e[0]=='not': return ('not',randomize_expr(e[1],k,rng))
    return (e[0],randomize_expr(e[1],k,rng),randomize_expr(e[2],k,rng))

def record(k,d,state,masks_sorted,env):
    best,mem,cov=ID.analyze_full(k,d,state,masks_sorted,env)
    e=best[2]; met=AB.metrics(e,d)
    mvars=[ID.expr_vars(c[2]) for c in mem]
    all_lits=[v for vs in mvars for v in vs]
    return {'leader':repr(e),'leader_size':float(len(ID.expr_vars(e))),
      'mean_member_size':float(np.mean([len(vs) for vs in mvars])) if mvars else 0.0,
      'leader_score':float(best[0]),'cf':float(met['cf']),
      'equiv':bool(met['equiv']),'Q':len(mem),
      'causal_literal_share':float(np.mean([v<2 for v in all_lits])) if all_lits else 0.0},best

def run_rep(args):
    k,rep,d,envs=args
    pool,state,generated,evaluated=AB.search_state(d,k,BEAMS[k])
    masks_sorted=sorted(((mask,sz,(mask^d['ym']).bit_count()/80,mp)
        for mask,(sz,mp) in state.items()),
        key=lambda t:t[2]/2+AB.SIZE_PENALTY*t[1])
    # NAPOMENA: err_a nazivnik mora biti N_TRAIN kao u ID;
    # ispravljeno dolje ponovnim sortiranjem tocnom formulom.
    import test_a5_adversarial_izvan_xor as M
    masks_sorted=sorted(((mask,sz,(mask^d['ym']).bit_count()/M.N_TRAIN,mp)
        for mask,(sz,mp) in state.items()),
        key=lambda t:t[2]/2+AB.SIZE_PENALTY*t[1])
    res={'generated':generated,'evaluated':evaluated}
    rec,_=record(k,d,state,masks_sorted,envs[ID.name(50)])
    res['W50_real']=rec
    for w in CELLS:
        env=envs[ID.name(w)]
        real,best=record(k,d,state,masks_sorted,env)
        res[f'W{w}_real']=real
        # N0: random sadrzaj, ista forma vodje
        rng=random.Random(20261260+100000*k+1000*rep+w)
        scores=[];cfs=[];eqs=[]
        for _ in range(N0_DRAWS):
            e2=randomize_expr(best[2],k,rng)
            scores.append(ID.score_in_env(e2,d,env))
            m2=AB.metrics(e2,d); cfs.append(m2['cf']); eqs.append(m2['equiv'])
        res[f'W{w}_N0']={'leader_size':real['leader_size'],
          'mean_member_size':real['mean_member_size'],
          'leader_score':float(np.mean(scores)),'cf':float(np.mean(cfs)),
          'equiv':float(np.mean(eqs)),'Q':real['Q'],
          'causal_literal_share':float('nan')}
        for tag,fn,seed0 in (('N1',n1_env,20261270),('N2',n2_env,20261280)):
            env_n=fn(env,seed0+100000*k+1000*rep+w)
            rec_n,_=record(k,d,state,masks_sorted,env_n)
            res[f'W{w}_{tag}']=rec_n
    return res

def boot_diff(a,b,seed,B=10000):
    d=np.array(a,float)-np.array(b,float)
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(d),size=(B,len(d)))
    bm=d[idx].mean(axis=1)
    p=float((np.sum(bm<=0)+1)/(B+1))
    return float(d.mean()),[float(np.percentile(bm,2.5)),float(np.percentile(bm,97.5))],p

def analyze(k,reps):
    gen=sum(r['generated'] for r in reps)
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated {gen}/{REPL[k]['gen']} ===")
    assert gen==REPL[k]['gen']
    out={'k':k,'generated':gen,'cells':{}}
    for w in CELLS:
        real=[r[f'W{w}_real'] for r in reps]
        cf=float(np.mean([x['cf'] for x in real])); eq=sum(x['equiv'] for x in real)
        acc=sum(x['Q']<=2 for x in real)
        exp=REPL[k][w]; ok=(round(cf,3),eq,acc)==exp
        print(f"Replikacija W{w}: CF {cf:.3f}/{exp[0]} ekviv {eq}/{exp[1]} accept {acc}/{exp[2]} -> {'OK' if ok else 'ODSTUPANJE'}")
        assert ok
        cell={}
        for cond in ('real','N0','N1','N2'):
            rows=[r[f'W{w}_{cond}'] for r in reps]
            cell[cond]={m:float(np.nanmean([x[m] for x in rows]))
                        for m in ('leader_size','mean_member_size','leader_score','cf','equiv','Q','causal_literal_share')}
            cell[cond]['size_eq4']=float(np.mean([x['leader_size']==4 for x in rows]))
            c=cell[cond]
            print(f"W{w} {cond:4s} size {c['leader_size']:.3f} eq4 {c['size_eq4']:.3f} member {c['mean_member_size']:.3f} score {c['leader_score']:.3f} CF {c['cf']:.3f} ekviv {c['equiv']:.3f} Q {c['Q']:.1f} causal {c['causal_literal_share']:.3f}")
        cell['adv']={}
        for cond in ('N0','N1','N2'):
            adv,ci,p=boot_diff([r[f'W{w}_{cond}']['leader_score'] for r in reps],
                               [r[f'W{w}_real']['leader_score'] for r in reps],
                               20261290+1000*k+10*w+len(cond))
            # form closeness advantage: |size-4| null - real
            fadv,fci,_=boot_diff([abs(r[f'W{w}_{cond}']['leader_size']-4) for r in reps],
                                 [abs(r[f'W{w}_real']['leader_size']-4) for r in reps],
                                 20261300+1000*k+10*w+len(cond))
            passed=bool(adv>=0.02 and ci[0]>0)
            cell['adv'][cond]={'score_adv':adv,'ci':ci,'p_boot':p,
                               'form_adv':fadv,'form_ci':fci,'pass':passed}
            print(f"W{w} Real>{cond}: score adv {adv:+.3f} CI[{ci[0]:+.3f},{ci[1]:+.3f}] p={p:.4f} form adv {fadv:+.3f} CI[{fci[0]:+.3f},{fci[1]:+.3f}] -> {'PASS' if passed else 'FAIL'}")
        out['cells'][str(w)]=cell
    r50=[r['W50_real'] for r in reps]
    out['W50_real']={m:float(np.mean([x[m] for x in r50])) for m in ('leader_size','mean_member_size','leader_score','cf','equiv','Q')}
    print('W50 real',out['W50_real'])
    return out

def main():
    quick='--quick' in sys.argv
    ks=[int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8,16]
    print('Strukturirani null N0/N1/N2, 200 ponavljanja po k, kriteriji prije pokretanja, prijedlog nije kanon'+(' [QUICK 2]' if quick else ''),flush=True)
    results={}
    for k in ks:
        data=gen_data(k); envs=ID.gen_envs_grid(k)
        n=2 if quick else REPS
        args=[(k,rep,data[rep],envs[rep]) for rep in range(n)]
        if quick:
            with Pool(2) as p: reps=p.map(run_rep,args)
            for r in reps: print(k,r['generated'],{key:(round(v['leader_score'],3),round(v['cf'],3)) for key,v in r.items() if isinstance(v,dict)})
            continue
        cache=f'{HERE}/cache_structured_null_k{k}.json'
        reps=json.load(open(cache)) if os.path.exists(cache) else []
        print(f'Cache k={k}: {len(reps)}/{REPS}',flush=True)
        with Pool(int(os.environ.get('POOL_N','4'))) as p:
            while len(reps)<REPS:
                chunk=args[len(reps):len(reps)+10]
                reps.extend(p.map(run_rep,chunk))
                json.dump(reps,open(cache,'w'))
                print(f'Napredak k={k}: {len(reps)}/{REPS}',flush=True)
        results[k]=analyze(k,reps)
    if quick: return
    # Holm primarnih W85 usporedbi
    prim=[]
    for k in (8,16):
        for cond in ('N0','N1','N2'):
            prim.append((results[k]['cells']['85']['adv'][cond]['p_boot'],k,cond))
    prim_sorted=sorted(prim); holm={}
    m=len(prim_sorted); running=0.0
    for i,(p,k,cond) in enumerate(prim_sorted):
        running=max(running,min(1.0,(m-i)*p)); holm[f'k{k}_{cond}']=running
    allpass=all(results[k]['cells']['85']['adv'][c]['pass'] for k in (8,16) for c in ('N0','N1','N2'))
    verdict=('FORMA NIJE ARTEFAKT po kriteriju (Real>N0,N1,N2 oba k na W85)' if allpass
             else 'KRITERIJ NIJE ISPUNJEN (barem jedan null objasnjava formu)')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    for k in (8,16):
        print(k,{c:results[k]['cells']['85']['adv'][c]['pass'] for c in ('N0','N1','N2')},
              'W75',{c:results[k]['cells']['75']['adv'][c]['pass'] for c in ('N0','N1','N2')})
    print('Holm p W85:',holm)
    print(verdict)
    json.dump({'results':results,'holm_w85':holm,'verdict':verdict},
              open(f'{HERE}/rezultati_structured_null.json','w'),indent=1,default=str)

if __name__=='__main__':
    main()
