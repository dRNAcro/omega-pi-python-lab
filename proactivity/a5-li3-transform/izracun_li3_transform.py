#!/usr/bin/env python3
"""
LI-3 transformacijska konzistentnost (A5) - STVARNA analiza
stvarno izvedenih odluka, PRIJEDLOG, nije kanon. 2026-12-15.
Copilot AR117: ne I(W)=I0 nego je li slijed transformacija
identiteta reproduktibilan: P(A->B), P(B->C)... dominantne
putanje naspram proizvoljnog A->D.
Podaci: cache_identity_k8/k16.json, 200 ponavljanja po k,
k8 BEAM128/k16 BEAM512, CORR4, W67.5..82.5 korak 2.5,
ref W50, eps=0.02. Bez novog searcha, ista data/CRN.
Dvije razine stanja:
 (1) klasa vodje A=isti izraz, B=ekviv drugi, C=neekviv
     obje uzrocne, D=neekviv ostalo (kao prije);
 (2) stupnjevani identitet S: 3=vodja je ref izraz;
     2=vodja nije, ali ref izraz u eps-kvorumu;
     1=ref nije u kvorumu, ali delta_ref<=eps;
     0=delta_ref>eps. S je ugnijezdjeni redoslijed gubitka.
KRITERIJI (zapisani prije pokretanja, po k):
 LI-3 STUPNJEVANA KONZISTENTNOST podrzana ako medju svim
 susjednim prijelazima S: >=70% su ostanak ili pad za
 tocno 1, reverzije (rast S) <10%, preskoci (pad >=2)
 <20%; i split-half (parna/neparna ponavljanja)
 total-variation udaljenost raspodjele tipova prijelaza
 <0.15 (reproduktibilnost).
 DOMINANTNA PUTANJA: udio najcesce pune S-putanje i top5;
 opisno, uz entropiju putanja.
 Klasa A/B/C/D: prijelazna matrica i udio direktnog A->D
 medju gubicima A; B/C medjustupanj smatra se prisutnim
 samo ako >=10% gubitaka A ide kroz B ili C.
 Hazard gubitka A po koraku i raspodjela prvog gubitka.
 Bootstrap upareni 10000 za kljucne udjele.
Ograde: ista data, S stupnjevi izbor dizajnera, jedna os.
"""
import json, os, collections, math
import numpy as np
GRID=[67.5,70,72.5,75,77.5,80,82.5]
SRC='/home/hatch/workspace/proactivity/a5-identity-rc'
HERE=os.path.dirname(os.path.abspath(__file__)); B=10000
def nm(a): return f'W{int(a) if float(a).is_integer() else a}C4'
def ci(x): return [float(np.percentile(x,2.5)),float(np.percentile(x,97.5))]
def klass(c):
    if c['leader_exact']: return 'A'
    if c['equiv']: return 'B'
    if c['both_causal']: return 'C'
    return 'D'
def analyze(k):
    reps=json.load(open(f'{SRC}/cache_identity_k{k}.json')); assert len(reps)==200
    S=[]; CL=[]
    for r in reps:
        ref=r['W50C4']['leader']; s=[]; cl=[]
        for a in GRID:
            c=r[nm(a)]; cl.append(klass(c))
            if c['leader_exact']: s.append(3)
            elif ref in set(c['qexpr']): s.append(2)
            elif c['delta_ref']<=0.02: s.append(1)
            else: s.append(0)
        S.append(s); CL.append(cl)
    S=np.array(S); 
    # transition types per rep
    types=[]  # per rep counts [stay, down1, skip, reversal]
    trans=collections.Counter(); ctrans=collections.Counter()
    for i in range(200):
        t=[0,0,0,0]
        for j in range(6):
            d=int(S[i,j+1]-S[i,j]); trans[(int(S[i,j]),int(S[i,j+1]))]+=1
            ctrans[(CL[i][j],CL[i][j+1])]+=1
            if d==0: t[0]+=1
            elif d==-1: t[1]+=1
            elif d<=-2: t[2]+=1
            else: t[3]+=1
        types.append(t)
    types=np.array(types,dtype=float); shares=types.sum(0)/types.sum()
    rng=np.random.default_rng(20261280+k)
    idx=rng.integers(0,200,size=(B,200))
    boot=types[idx].sum(axis=1); boot=boot/boot.sum(axis=1,keepdims=True)
    share_ci=[ci(boot[:,i]) for i in range(4)]
    # split half TV
    def dist(rows):
        x=types[rows].sum(0); return x/x.sum()
    tv=float(0.5*np.abs(dist(np.arange(0,200,2))-dist(np.arange(1,200,2))).sum())
    # paths
    paths=collections.Counter(tuple(S[i]) for i in range(200))
    top=paths.most_common(8)
    ent=-sum((n/200)*math.log2(n/200) for n in paths.values())
    cpaths=collections.Counter(''.join(CL[i]) for i in range(200))
    # hazard loss A
    hazard=[]; first_loss=collections.Counter()
    for j in range(6):
        at=sum(1 for i in range(200) if CL[i][j]=='A')
        lost=sum(1 for i in range(200) if CL[i][j]=='A' and CL[i][j+1]!='A')
        hazard.append({'from':GRID[j],'to':GRID[j+1],'at_risk':at,'lost':lost,'hazard':lost/at if at else None})
    for i in range(200):
        for j in range(7):
            if CL[i][j]!='A': first_loss[str(GRID[j])]+=1; break
        else: first_loss['never']+=1
    losses=sum(v for (a,b),v in ctrans.items() if a=='A' and b!='A')
    direct=ctrans.get(('A','D'),0); via=sum(ctrans.get(('A',x),0) for x in 'BC')
    # state occupancy
    occ={str(a):{str(s):float(np.mean(S[:,j]==s)) for s in range(4)} for j,a in enumerate(GRID)}
    # per-step S transition conditional
    step_trans=[]
    for j in range(6):
        m={}
        for s in range(4):
            rows=[i for i in range(200) if S[i,j]==s]
            if rows: m[str(s)]={str(t):float(np.mean(S[rows,j+1]==t)) for t in range(4) if np.any(S[rows,j+1]==t)}
        step_trans.append({'from':GRID[j],'to':GRID[j+1],'cond':m})
    supported=bool(shares[0]+shares[1]>=0.70 and shares[3]<0.10 and shares[2]<0.20 and tv<0.15)
    # replication
    checks={}
    for a,exp in [(67.5,(0.872,172) if k==8 else (0.656,129)),(75,(0.488,92) if k==8 else (0.156,26))]:
        cf=float(np.mean([r[nm(a)]['cf'] for r in reps])); eq=int(sum(r[nm(a)]['equiv'] for r in reps))
        checks[str(a)]={'cf':round(cf,3),'equiv_n':eq,'ok':round(cf,3)==exp[0] and eq==exp[1]}
    assert all(v['ok'] for v in checks.values())
    return {'k':k,'beam':128 if k==8 else 512,'grid':GRID,'occupancy_S':occ,
      'transition_shares':{'stay':float(shares[0]),'down1':float(shares[1]),'skip':float(shares[2]),'reversal':float(shares[3])},
      'transition_share_ci':share_ci,'split_half_TV':tv,'li3_supported':supported,
      'S_transitions':{f'{a}->{b}':v for (a,b),v in sorted(trans.items())},
      'class_transitions':{f'{a}->{b}':v for (a,b),v in sorted(ctrans.items())},
      'losses_A':losses,'direct_A_D':direct,'via_BC':via,
      'direct_frac':direct/losses if losses else None,
      'top_S_paths':[{'path':list(p),'n':n,'frac':n/200} for p,n in top],
      'top5_path_share':sum(n for _,n in paths.most_common(5))/200,
      'n_distinct_S_paths':len(paths),'path_entropy_bits':ent,
      'top_class_paths':[{'path':p,'n':n,'frac':n/200} for p,n in cpaths.most_common(8)],
      'hazard_loss_A':hazard,'first_loss_A':dict(first_loss),
      'step_transitions_S':step_trans,'replication_checks':checks}
def main():
    out={str(k):analyze(k) for k in [8,16]}
    for k,r in out.items():
        print(f"\n=== k={k} BEAM={r['beam']} LI3={r['li3_supported']} ===")
        print(' occupancy S3/2/1/0:',{a:[round(r['occupancy_S'][a][str(s)],3) for s in [3,2,1,0]] for a in r['occupancy_S']})
        print(' shares', {x:round(v,3) for x,v in r['transition_shares'].items()}, 'CI', [[round(x,3) for x in c] for c in r['transition_share_ci']], 'TV',round(r['split_half_TV'],3))
        print(' S trans',r['S_transitions']); print(' class trans',r['class_transitions'])
        print(' losses A',r['losses_A'],'direct D',r['direct_A_D'],'via BC',r['via_BC'],'direct frac',round(r['direct_frac'],3))
        print(' top S paths',r['top_S_paths'],'top5',r['top5_path_share'],'distinct',r['n_distinct_S_paths'],'entropy',round(r['path_entropy_bits'],3))
        print(' top class paths',r['top_class_paths'])
        print(' hazard',r['hazard_loss_A']); print(' first loss',r['first_loss_A'])
        print(' step cond',r['step_transitions_S']); print(' repl',r['replication_checks'])
    json.dump(out,open(f'{HERE}/rezultati_li3_transform.json','w'),indent=1,default=lambda x: float(x) if hasattr(x,'item') else str(x))
if __name__=='__main__': main()
