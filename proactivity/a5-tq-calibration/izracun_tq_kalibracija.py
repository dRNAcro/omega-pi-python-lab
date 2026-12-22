# TQ kalibracija iz ablation cachea (prijedlog, nije kanon)
# Kriteriji zapisani PRIJE izracuna (2026-12-15):
# - Podaci: cache ablation W67.5->W85, 200 pon/k, CORR=4, bez novog searcha.
#   Gated(TQ) = K3 ako Q1<=TQ inace K0 fallback. TQ=inf je K3 bez gatea.
# - Replikacija: TQ=2 mora reproducirati K1 CF iz ablation izvjestaja (3 dec).
# - Primarno: cross-fit (parna/neparna polovica): TQ bira se na jednoj polovici
#   maksimiziranjem srednjeg CF preko 5 celija transekta, primjenjuje na drugoj.
#   Uspjeh kalibracije: cross-fit CF > TQ=2 za >=0.02 uz upareni bootstrap
#   95% CI razlike bez nule, na oba k. Inace kalibracija nije podrzana.
# - Sekundarno (opisno, in-sample): cijela TQ krivulja po celiji; oracle TQ po
#   celiji oznacen kao gornja granica, ne rezultat.
# - Ograda: isti generator/pool/fallback kao ablation; TQ odabran na istim
#   podacima bez cross-fita bio bi overfit, zato primarni kriterij cross-fit.
import json, os, random, statistics as st
CELLS=["W67.5C4","W72.5C4","W77.5C4","W82.5C4","W85C4"]
GRID=[1,2,3,4,6,8,12,16,24,32,48,64,96,128,10**9]
BASE=os.path.expanduser("~/workspace/proactivity/a5-ablation-w675-w85")
def gated(rep,cell,tq):
    c=rep[cell]; return c["K3"]["cf"] if c["Q1"]<=tq else c["K0"]["cf"]
def mean_cf(reps,tq,cells=CELLS):
    return st.mean(gated(r,c,tq) for r in reps for c in cells)
def boot_diff(pairs,seed=20261215,B=10000):
    # pairs: per-rep mean diff across cells
    rng=random.Random(seed); n=len(pairs); out=[]
    for _ in range(B):
        out.append(st.mean(pairs[rng.randrange(n)] for _ in range(n)))
    out.sort(); return out[int(.025*B)],out[int(.975*B)]
res={}
for k in (8,16):
    reps=json.load(open(f"{BASE}/cache_k{k}.json"))
    assert len(reps)==200
    # replikacija TQ=2
    rep2={c:round(st.mean(gated(r,c,2) for r in reps),3) for c in CELLS}
    curve={str(tq):round(mean_cf(reps,tq),4) for tq in GRID}
    per_cell={c:{str(tq):round(st.mean(gated(r,c,tq) for r in reps),3) for tq in GRID} for c in CELLS}
    ar={c:{str(tq):round(st.mean(r[c]["Q1"]<=tq for r in reps),3) for tq in GRID} for c in CELLS}
    # cross-fit
    halves=[reps[0::2],reps[1::2]]; chosen=[]
    diffs=[]; diffs_k3=[]
    for i in range(2):
        train,test=halves[i],halves[1-i]
        tq=max(GRID,key=lambda t:mean_cf(train,t)); chosen.append(tq)
        for r in test:
            diffs.append(st.mean(gated(r,c,tq)-gated(r,c,2) for c in CELLS))
            diffs_k3.append(st.mean(gated(r,c,tq)-gated(r,c,10**9) for c in CELLS))
    cf_cross=st.mean(gated(r,c,2) for r in reps for c in CELLS)+st.mean(diffs)
    res[k]={"replikacija_TQ2":rep2,"krivulja_srednji_CF":curve,"po_celiji_CF":per_cell,"AR":ar,
      "crossfit_odabrani_TQ":chosen,"crossfit_CF":round(cf_cross,4),
      "TQ2_CF":round(mean_cf(reps,2),4),"K3_bez_gatea_CF":round(mean_cf(reps,10**9),4),
      "diff_cross_vs_TQ2":round(st.mean(diffs),4),"CI_diff_vs_TQ2":[round(x,4) for x in boot_diff(diffs)],
      "diff_cross_vs_K3":round(st.mean(diffs_k3),4),"CI_diff_vs_K3":[round(x,4) for x in boot_diff(diffs_k3,seed=20261216)]}
    print(f"k={k} replikacija TQ2 {rep2}")
    print(f"  krivulja {curve}")
    print(f"  cross-fit TQ {chosen} CF {res[k]['crossfit_CF']} vs TQ2 {res[k]['TQ2_CF']} diff {res[k]['diff_cross_vs_TQ2']} CI {res[k]['CI_diff_vs_TQ2']} vs K3 {res[k]['K3_bez_gatea_CF']} diff {res[k]['diff_cross_vs_K3']} CI {res[k]['CI_diff_vs_K3']}")
    for c in CELLS: print(f"  {c} CF {per_cell[c]}")
json.dump(res,open(os.path.expanduser("~/workspace/proactivity/a5-tq-calibration/rezultati_tq_kalibracija.json"),"w"),indent=1)
