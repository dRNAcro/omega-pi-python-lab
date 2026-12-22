"""QS survival (Copilot AR111) iz postojecih checkpoint podataka
stabilnosti kvoruma. Prijedlog, nije kanon. Bez novog searcha.

Copilot: QS(W)=AUC(W)/AUCref, AUCref~0.86, survival QS>=0.75
(AUC>=0.645). Napomena: 0.868/0.853 su POOLED AUC preko svih
celija, ne AUC funkcionalne zone; AUC~0.5 je unutar granicne
celije. Ovdje: AUC po celiji iz checkpointa (qs_early ->
kasnija vecina ekviv, ista definicija kao izvorni test),
bootstrap CI, literalni Copilotov omjer + korigirani omjer
iznad slucajnosti (AUC-0.5)/(AUCref-0.5).
"""
import pickle, random, statistics, json, os

CELLS=['CORR0','W65C4','W70C3','W75C4','W85C4']
BASE=os.path.expanduser('~/workspace/proactivity/a5-quorum-stability-time')
rng=random.Random(20261215)

def auc(scores, labels):
    pos=[s for s,l in zip(scores,labels) if l==1]
    neg=[s for s,l in zip(scores,labels) if l==0]
    if not pos or not neg: return None
    # Mann-Whitney rank method with ties, O(n log n)
    pairs=sorted(zip(scores,labels))
    rank_sum_pos=0.0; i=0; n=len(pairs)
    while i<n:
        j=i
        while j<n and pairs[j][0]==pairs[i][0]: j+=1
        avg_rank=(i+1+j)/2.0  # ranks i+1..j
        rank_sum_pos+=avg_rank*sum(l for _,l in pairs[i:j])
        i=j
    return (rank_sum_pos-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))

def boot_ci(scores, labels, B=10000):
    n=len(scores); vals=[]
    for _ in range(B):
        idx=[rng.randrange(n) for _ in range(n)]
        a=auc([scores[i] for i in idx],[labels[i] for i in idx])
        if a is not None: vals.append(a)
    if len(vals)<100: return (None,None,len(vals))
    vals.sort()
    return (vals[int(0.025*len(vals))], vals[int(0.975*len(vals))-1], len(vals))

out={}
for k in (8,16):
    reps=pickle.load(open(f'{BASE}/checkpoint_k{k}.pkl','rb'))
    print(f'=== k={k} ===')
    rows_all_s=[]; rows_all_l=[]
    out[k]={}
    for cell in CELLS:
        s=[r[cell]['qs_early'] for r in reps]
        l=[1 if r[cell]['equiv_late']>=0.5 else 0 for r in reps]
        rows_all_s+=s; rows_all_l+=l
        a=auc(s,l); lo,hi,nb=boot_ci(s,l)
        cf=statistics.mean(r[cell]['cf_all'] for r in reps)
        qs_j=statistics.mean(r[cell]['qs'] for r in reps)
        out[k][cell]=dict(auc=a,ci=[lo,hi],pos=sum(l),neg=len(l)-sum(l),cf=cf,qs_jaccard=qs_j,boot_valid=nb)
        print(f"{cell:7s} pos {sum(l):3d}/200 AUC {a if a is None else round(a,4)} CI [{lo},{hi}] CF {cf:.3f} QS_jacc {qs_j:.3f}")
    pa=auc(rows_all_s,rows_all_l); lo,hi,nb=boot_ci(rows_all_s,rows_all_l)
    out[k]['POOLED']=dict(auc=pa,ci=[lo,hi],pos=sum(rows_all_l),neg=len(rows_all_l)-sum(rows_all_l))
    print(f"POOLED  pos {sum(rows_all_l)}/1000 AUC {pa:.4f} CI [{lo:.4f},{hi:.4f}]")

# Copilot literal
aucref_copilot=statistics.median([out[8]['POOLED']['auc'],out[16]['POOLED']['auc']])
print(f"\nAUCref Copilot (median pooled 0.868/0.853) = {aucref_copilot:.4f}; prag 0.75*AUCref={0.75*aucref_copilot:.4f}")
print(f"QS pri slucajnosti AUC=0.5: {0.5/aucref_copilot:.4f} (klasifikacija: prijelazna, ne raspad)")
print(f"Raspad QS<0.5 trazi AUC<{0.5*aucref_copilot:.4f} (ispod slucajnosti)")
for k in (8,16):
    for cell in CELLS:
        a=out[k][cell]['auc']
        if a is None:
            print(f"k{k} {cell}: AUC nedefiniran (pos {out[k][cell]['pos']}) -> QS nedefiniran")
        else:
            qs=a/aucref_copilot
            qsc=(a-0.5)/(aucref_copilot-0.5)
            print(f"k{k} {cell}: AUC {a:.4f} QS_literal {qs:.4f} QS_korigiran {qsc:.4f} survival_literal {qs>=0.75} survival_korig {qsc>=0.75}")

# Corrected reference: median per-cell AUC in PASS/functional cells
# PASS by original verdict: k8 CORR0,W65C4,W70C3; k16 CORR0 only.
func={8:['CORR0','W65C4','W70C3'],16:['CORR0']}
for k in (8,16):
    vals=[out[k][c]['auc'] for c in func[k] if out[k][c]['auc'] is not None]
    print(f"k{k} funkcionalne celije {func[k]} AUC {vals} median {statistics.median(vals) if vals else None}")

json.dump(out,open(os.path.expanduser('~/workspace/proactivity/a5-qs-survival/rezultati_qs_survival.json'),'w'),indent=1)
