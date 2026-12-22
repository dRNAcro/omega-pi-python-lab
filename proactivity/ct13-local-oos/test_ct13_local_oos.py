#!/usr/bin/env python3
"""
CT-13 Rev C LOKALNI OOS pilot. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. Kontekst AR168.
Primarno lokalna dostatnost H_L: EQ _|_ (P,Q,S) | Z unutar
istine i okoline. Transport (leave-one-truth/env) sekundarno
iz istih podataka, bez dodatnog biranja. Pilot ne donosi
potvrdnu presudu razdvojivosti; granice se NE popustaju.

DEFINICIJE ZAKLJUCANE PRIJE IZVEDBE:
200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026142000, AND2/XOR2/ANDOR4/ORAND4, OLD/NEW,
zamrznuti poolovi. Celije P{OFF,CP} x Q{Q0 eps0.02 po
P-scoreu, Q1 tie_frac0.05 P0REF} x S{S0 argmin(errA,size,seq),
S1 proxy RA score-blind} identicne M1/MF pilotu; Z isti
nedegenerirani predselekcijski vektor (19 polja, bez
equiv/EQ/odabranog kandidata, racunat prije S odabira;
Z ne ovisi o S). G odgodjen, ENV izvan primarnog.

JEDINICA I FOLDOVI: opazanje = rep x celija (8 celija po
repu dijele isti pool). LOKALNI model trenira se ZASEBNO
po stratumu k x istina x okolina (16 stratuma, svaki
200 repova x 8 celija). Grupni OOS: 5 foldova, fold =
rep mod 5 unutar stratuma; svih 8 celija istog repa/poola
u istom foldu (nema curenja istog poola train/test).
Isti foldovi za M1 i MF i obje klase modela.
Standardizacija samo train fold.

MODELI: M1 EQ=f(Z); MF EQ=f(Z,P,Q,S,P:Q,P:S,Q:S,P:Q:S).
Ista klasa/pravilo: (a) linearni ridge lambda=1.0;
(b) RBF kernel ridge lambda=1.0, gamma=1/d. Bez tuninga,
obje klase prijavljene, nijedna se ne bira po rezultatu.

MJERE (jasno odvojene):
- PRIMARNO celijska sredina: OOS predikcije usrednjene
  preko 200 repova po celiji (128 celija) vs sredina EQ;
  MAE i max |rezidual| preko 128 celija; DeltaMAE=M1-MF.
- Fold-celija: sredine po foldu (640 fold-celija), MAE/max
  sekundarno.
- Po repu: MAE binarnog EQ (deskriptivno; granica 0.02
  nije definirana za binarni ishod).
- Reziduali celijske sredine po P/Q/S, k, okolini, istini,
  stratumu; raspon fold MAE (po repu).
- Intervali: cluster bootstrap B=1000 preko repova unutar
  stratuma (isti rep indeks za svih 8 celija), bez refita,
  uvjetno na OOS predikcije; percentilni 95% CI za
  celijski MAE/max/DeltaMAE.
- Sekundarno transport: leave-one-truth-out i
  leave-one-env-out na agregiranim celijama (kao M1/MF
  pilot), isti podaci, bez biranja.

GRANICE (ne popustaju se): MAE<=0.02, max<=0.05,
DeltaMAE<=0.01, na celijskoj sredini, po klasi modela.
Presuda po klasi: M1 prolazi sve tri = lokalna dostatnost
podrzana u pilotu; M1 pada, MF prolazi = dostatnost
odbijena; oba padaju = neidentificirano (DeltaMAE~0 uz
oba losa NIJE dostatnost). Uspjeh lokalnog splita nije
dokaz univerzalnog mehanizma (model vidi istu istinu/
okolinu u train).
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-m1mf-pilot')
import test_ct13_m1mf_pilot as M
M.BASE = 2026142000
M.CT13.BASE = M.BASE
BASE = M.BASE; REPS = 200; NFOLD = 5
TRUTHS, ENVS, CELLS = M.TRUTHS, M.ENVS, M.CELLS
HERE = os.path.dirname(os.path.abspath(__file__))


def stratum_arrays(reps, env, truth):
    """X_Z, X_MF, y, rep_id, cell_id za jedan stratum."""
    Z, F, y, rid, cid = [], [], [], [], []
    for r in reps:
        for ci, (P, Q, S) in enumerate(CELLS):
            c = r['cells'][env][truth][f'{P}_{Q}_{S}']
            p = 1.0 if P == 'CP' else 0.0
            q = 1.0 if Q == 'Q1' else 0.0
            s = 1.0 if S == 'S1' else 0.0
            Z.append(c['z'])
            F.append(list(c['z']) + [p, q, s, p*q, p*s, q*s, p*q*s])
            y.append(c['eq']); rid.append(r['rep']); cid.append(ci)
    return (np.array(Z), np.array(F), np.array(y),
            np.array(rid), np.array(cid))


def fit_stratum(args):
    k, env, truth, reps = args
    Z, F, y, rid, cid = stratum_arrays(reps, env, truth)
    preds = {f'{kind}_{model}': np.full(len(y), np.nan)
             for kind in ('M1', 'MF') for model in ('ridge', 'kernel')}
    for fold in range(NFOLD):
        te = (rid % NFOLD) == fold
        tr = ~te
        for kind, X in (('M1', Z), ('MF', F)):
            for model in ('ridge', 'kernel'):
                preds[f'{kind}_{model}'][te] = M.fit_predict(
                    X[tr], y[tr], X[te], model)
    return {'k': k, 'env': env, 'truth': truth, 'y': y.tolist(),
            'rid': rid.tolist(), 'cid': cid.tolist(),
            'pred': {n: v.tolist() for n, v in preds.items()}}


def cell_stats(strata, rep_idx=None):
    """Celijske sredine (128) iz OOS predikcija; rep_idx:
    dict k->lista rep indeksa za bootstrap (isti preko stratuma
    istog k). Vraca dict model -> (mae, max, resid array, meta)."""
    names = ('M1_ridge', 'MF_ridge', 'M1_kernel', 'MF_kernel')
    resid = {n: [] for n in names}; meta = []
    for st in strata:
        y = np.array(st['y']); rid = np.array(st['rid'])
        cid = np.array(st['cid'])
        if rep_idx is not None:
            # bootstrap: tezine po repu
            w_rep = np.bincount(rep_idx[st['k']],
                                minlength=max(rid) + 1).astype(float)
            w = w_rep[rid]
        else:
            w = np.ones(len(y))
        for ci, (P, Q, S) in enumerate(CELLS):
            m = cid == ci
            meta.append({'k': st['k'], 'env': st['env'],
                         'truth': st['truth'], 'P': P, 'Q': Q, 'S': S,
                         'eq': float(np.average(y[m], weights=w[m]))})
            for n in names:
                pr = np.array(st['pred'][n])
                resid[n].append(float(np.average(pr[m], weights=w[m])
                                      - np.average(y[m], weights=w[m])))
    out = {}
    for n in names:
        r = np.array(resid[n])
        out[n] = {'mae': float(np.mean(np.abs(r))),
                  'max_resid': float(np.max(np.abs(r))),
                  'resid': r}
    for model in ('ridge', 'kernel'):
        out[f'deltaMAE_{model}'] = (out[f'M1_{model}']['mae']
                                    - out[f'MF_{model}']['mae'])
    return out, meta


def main():
    quick = '--quick' in sys.argv
    reps_n = 10 if quick else REPS
    print('CT-13 Rev C lokalni OOS pilot, stvarno, prijedlog nije '
          'kanon' + (' [QUICK]' if quick else ''), flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache))
            print(f'k={k} cache {len(reps)}', flush=True)
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(M.run_rep,
                                      [(k, r) for r in todo[s:s+step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(M.CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps_by_k[k] = [r for r in reps if r['rep'] < reps_n]

    tasks = [(k, e, t, reps_by_k[k]) for k in (8, 16)
             for e in ENVS for t in TRUTHS]
    with Pool(int(os.environ.get('POOL_N', '4'))) as p:
        strata = p.map(fit_stratum, tasks)
    print(f'stratuma {len(strata)}', flush=True)

    cs, meta = cell_stats(strata)
    results = {'design': {'reps_per_k': reps_n, 'base': BASE,
                          'nfolds': NFOLD, 'znames': M.ZNAMES,
                          'cells': [f'{p}_{q}_{s}' for p, q, s in CELLS],
                          'eq_macro': float(np.mean([m['eq']
                                                     for m in meta]))}}
    local = {}
    for n in ('M1_ridge', 'MF_ridge', 'M1_kernel', 'MF_kernel'):
        r = cs[n]['resid']
        # po repu MAE i fold MAE
        per_rep, fold_mae = [], []
        for st in strata:
            y = np.array(st['y']); pr = np.array(st['pred'][n])
            rid = np.array(st['rid'])
            per_rep.extend(np.abs(pr - y).tolist())
            for fold in range(NFOLD):
                m = (rid % NFOLD) == fold
                fold_mae.append(float(np.mean(np.abs(pr[m] - y[m]))))
        local[n] = {
            'cell_mae': cs[n]['mae'], 'cell_max_resid': cs[n]['max_resid'],
            'per_rep_mae': float(np.mean(per_rep)),
            'fold_per_rep_mae_range': [float(min(fold_mae)),
                                       float(max(fold_mae))],
            'cell_mae_by_P': {p: float(np.mean(np.abs(
                r[[i for i, m in enumerate(meta) if m['P'] == p]])))
                for p in ('OFF', 'CP')},
            'cell_mae_by_Q': {q: float(np.mean(np.abs(
                r[[i for i, m in enumerate(meta) if m['Q'] == q]])))
                for q in ('Q0', 'Q1')},
            'cell_mae_by_S': {s: float(np.mean(np.abs(
                r[[i for i, m in enumerate(meta) if m['S'] == s]])))
                for s in ('S0', 'S1')},
            'cell_mae_by_k': {str(k): float(np.mean(np.abs(
                r[[i for i, m in enumerate(meta) if m['k'] == k]])))
                for k in (8, 16)},
            'cell_mae_by_env': {e: float(np.mean(np.abs(
                r[[i for i, m in enumerate(meta) if m['env'] == e]])))
                for e in ENVS},
            'cell_mae_by_truth': {t: float(np.mean(np.abs(
                r[[i for i, m in enumerate(meta) if m['truth'] == t]])))
                for t in TRUTHS},
            'cell_mae_by_stratum': {
                f"k{st['k']}_{st['env']}_{st['truth']}": float(np.mean(
                    np.abs(r[[i for i, m in enumerate(meta)
                              if m['k'] == st['k'] and m['env'] == st['env']
                              and m['truth'] == st['truth']]])))
                for st in strata}}
        print(f"local {n} cellMAE={local[n]['cell_mae']:.4f} "
              f"max={local[n]['cell_max_resid']:.4f} "
              f"perRepMAE={local[n]['per_rep_mae']:.4f}", flush=True)
    for model in ('ridge', 'kernel'):
        local[f'deltaMAE_{model}'] = cs[f'deltaMAE_{model}']
        print(f"local deltaMAE {model}={cs[f'deltaMAE_{model}']:+.4f}",
              flush=True)
    # fold-celija MAE/max
    for n in ('M1_ridge', 'MF_ridge', 'M1_kernel', 'MF_kernel'):
        fr = []
        for st in strata:
            y = np.array(st['y']); pr = np.array(st['pred'][n])
            rid = np.array(st['rid']); cid = np.array(st['cid'])
            for fold in range(NFOLD):
                for ci in range(len(CELLS)):
                    m = ((rid % NFOLD) == fold) & (cid == ci)
                    fr.append(abs(float(pr[m].mean() - y[m].mean())))
        local[n]['fold_cell_mae'] = float(np.mean(fr))
        local[n]['fold_cell_max'] = float(np.max(fr))
    results['local'] = local
    results['eq_cells'] = meta

    if not quick:
        # cluster bootstrap preko repova, bez refita
        rng = np.random.default_rng(BASE + 900000)
        B = 1000
        boot = {n: [] for n in ('M1_ridge', 'MF_ridge',
                                'M1_kernel', 'MF_kernel')}
        boot_max = {n: [] for n in boot}
        boot_delta = {'ridge': [], 'kernel': []}
        for b in range(B):
            idx = {k: rng.integers(0, reps_n, size=reps_n).tolist()
                   for k in (8, 16)}
            csb, _ = cell_stats(strata, idx)
            for n in boot:
                boot[n].append(csb[n]['mae'])
                boot_max[n].append(csb[n]['max_resid'])
            for model in boot_delta:
                boot_delta[model].append(csb[f'deltaMAE_{model}'])
        ci = {}
        for n in boot:
            ci[n] = {'cell_mae_ci': [float(np.percentile(boot[n], 2.5)),
                                     float(np.percentile(boot[n], 97.5))],
                     'cell_max_ci': [float(np.percentile(boot_max[n], 2.5)),
                                     float(np.percentile(boot_max[n], 97.5))],
                     'p_mae_le_002': float(np.mean(
                         [v <= 0.02 for v in boot[n]])),
                     'p_max_le_005': float(np.mean(
                         [v <= 0.05 for v in boot_max[n]]))}
        for model, vals in boot_delta.items():
            ci[f'deltaMAE_{model}'] = {
                'ci': [float(np.percentile(vals, 2.5)),
                       float(np.percentile(vals, 97.5))],
                'p_le_001': float(np.mean([v <= 0.01 for v in vals]))}
        results['bootstrap_local'] = ci
        print('boot', json.dumps(ci), flush=True)
        # sekundarno transport iz istih podataka
        cells = M.aggregate(reps_by_k)
        for scheme in ('truth', 'env'):
            ev = M.evaluate(cells, scheme)
            results[f'transport_{scheme}'] = {
                n: {kk: ev[n][kk] for kk in ('mae', 'max_resid')}
                for n in ('M1_ridge', 'MF_ridge',
                          'M1_kernel', 'MF_kernel')}
            results[f'transport_{scheme}']['deltaMAE_ridge'] = \
                ev['deltaMAE_M1_MF_ridge']
            results[f'transport_{scheme}']['deltaMAE_kernel'] = \
                ev['deltaMAE_M1_MF_kernel']
            print(f"transport {scheme} M1ridge="
                  f"{ev['M1_ridge']['mae']:.4f} MFridge="
                  f"{ev['MF_ridge']['mae']:.4f}", flush=True)
        json.dump(M.CT8.sanitize(results),
                  open(f'{HERE}/rezultati_ct13_local_oos.json', 'w'),
                  indent=1)


if __name__ == '__main__':
    main()
