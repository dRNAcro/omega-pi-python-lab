#!/usr/bin/env python3
"""
LI-5 Form Invariance Across Collapse - STVARNO izvedene odluke,
PRIJEDLOG, nije kanon. 2026-12-15.
Copilotova presuda AR119: LI-4 forma prezivljava, sadrzaj ne;
LI-5 mjeri F(W) kroz cijeli transferni raspon i DeltaF(W):
  F(W) ~= const        -> forma je stvarna invarijanta
  F(W) monotono pada   -> forma degradira sporije od sadrzaja
  F(W) reorganizira se -> nema prave invarijante, hijerarhija kolapsa

OPERACIONALIZACIJA (zakljucana prije pokretanja ovog izracuna;
podaci su stvarno izvedene odluke testa identiteta, 200
ponavljanja po k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4,
bez novog searcha, ista data/CRN kao LI-3/LI-4, nije svjeza
potvrda; F komponente izabrane su iz LI-4 rezultata, pa je
LI-5 opis putanje tih komponenti, ne neovisna potvrda):
  W mreza: 50,60,65,67.5,70,72.5,75,77.5,80,82.5,85 (sva
  ponavljanja, bez uvjetovanja na klasu vodje).
  F komponente (LI-4 jake invarijante forme, odvojeno, bez
  kompozita koji bi maskirao razlike):
    leader_size, mean_member_size, leader_score
  + udio leader_size==4 kao distribucijska kontrola.
  Sadrzajne kontrole: causal_literal_share kvoruma, I, CF.
  Za svaku komponentu: sredina po W, susjedni DeltaF,
  ukupna promjena W85-W50 (upareni bootstrap 10000), nagib
  po 10 bodova W (bootstrap regresija sredina), raspon
  max-min sredina, Spearman rho sredina vs W.
  Tolerancije konstantnosti (prije pokretanja): size mjere
  raspon<=0.30 literala i |ukupna promjena|<=0.30; score
  raspon<=0.06 i |ukupna promjena|<=0.06.
  Perm null postoji na W67.5/75/85: retention
  R(W)=(F(W)-F_perm(W))/(F(W50)-F_perm(W)) kao dijagnostika
  prati li forma null putanju (artefakt okoline).
KRITERIJI (prije pokretanja, po komponenti i k):
  CONST: raspon i |ukupna promjena| unutar tolerancije.
  MONOTONA PROMJENA: nije CONST, |Spearman|>=0.90 i CI95
    ukupne promjene iskljucuje 0.
  REORGANIZACIJA: nije CONST ni monotona.
  LI-5 presuda: FORMA INVARIJANTA ako sve 3 komponente CONST
  na oba k; FORMA SE MIJENJA SPORIJE OD SADRZAJA ako barem
  jedna komponenta nije CONST ali normalizirana promjena
  forme |(F85-F50)/(F50-F_perm85)| < 0.5 na oba k dok
  sadrzajne kontrole padaju >=0.5 apsolutno; inace
  REORGANIZACIJA / nema invarijante.
  Replikacija: generated 196/197, ekviv W85 6/0, CF W85
  0.071/0.032, accept Q<=2 W85 2/0 (odstupanje = stani).
Ograde: F izabran post-hoc iz LI-4; ista data; perm null
uklanja strukturu okoline; jedna os CORR=4; beam raste s k;
okolinu/gramatiku dao dizajner.
"""
import ast, json, os
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = '/home/hatch/workspace/proactivity/a5-identity-rc'
WS = [50, 60, 65, 67.5, 70, 72.5, 75, 77.5, 80, 82.5, 85]
PERM_WS = [67.5, 75, 85]
TOL = {'leader_size': 0.30, 'mean_member_size': 0.30,
       'leader_score': 0.06}
FORM = list(TOL)
CONTENT = ['causal_literal_share', 'I', 'cf']
REPLICATION = {8: (196, 6, 0.071, 2), 16: (197, 0, 0.032, 0)}

def expr_vars(e, out=None):
    if out is None: out = []
    if e[0] == 'lit': out.append(e[1])
    elif e[0] == 'not': expr_vars(e[1], out)
    else: expr_vars(e[1], out); expr_vars(e[2], out)
    return out

def features(rec):
    lv = expr_vars(ast.literal_eval(rec['leader']))
    members = [ast.literal_eval(s) for s in rec['qexpr']]
    mvars = [expr_vars(m) for m in members]
    all_lits = [v for vs in mvars for v in vs]
    return {
        'leader_size': float(len(lv)),
        'leader_size_eq4': float(len(lv) == 4),
        'mean_member_size': float(np.mean([len(vs) for vs in mvars]))
                            if mvars else 0.0,
        'leader_score': float(rec['leader_score']),
        'causal_literal_share': float(np.mean([v < 2 for v in all_lits]))
                                if all_lits else 0.0,
        'I': float(rec['I']), 'cf': float(rec['cf']),
    }

def cell_key(w, perm=False):
    s = ('%g' % w) + 'C4' + ('_perm' if perm else '')
    return 'W' + s

def analyze(k):
    reps = json.load(open(f'{SRC}/cache_identity_k{k}.json'))
    assert len(reps) == 200
    gen = sum(r['generated'] for r in reps)
    eq85 = sum(r['W85C4']['equiv'] for r in reps)
    cf85 = float(np.mean([r['W85C4']['cf'] for r in reps]))
    acc85 = sum(r['W85C4']['Q'] <= 2 for r in reps)
    exp = REPLICATION[k]
    ok = (gen, eq85, round(cf85, 3), acc85) == exp
    print(f"Replikacija k={k}: generated {gen}/{exp[0]}, ekvivW85 "
          f"{eq85}/{exp[1]}, CFW85 {cf85:.3f}/{exp[2]}, "
          f"acceptW85 {acc85}/{exp[3]} -> {'OK' if ok else 'ODSTUPANJE'}")
    assert ok
    # data[comp] = (n_rep x n_W) ; perm_data[comp][w] = array
    comps = FORM + ['leader_size_eq4'] + CONTENT
    data = {c: np.zeros((200, len(WS))) for c in comps}
    perm = {c: {} for c in comps}
    for i, r in enumerate(reps):
        for j, w in enumerate(WS):
            f = features(r[cell_key(w)])
            for c in comps: data[c][i, j] = f[c]
        for w in PERM_WS:
            f = features(r[cell_key(w, perm=True)])
            for c in comps:
                perm[c].setdefault(w, np.zeros(200))[i] = f[c]
    rng = np.random.default_rng(20261215 + k)
    B = 10000
    idx = rng.integers(0, 200, size=(B, 200))
    warr = np.array(WS, dtype=float)
    out = {}
    print(f"\nk={k}  W: " + " ".join(f"{w:g}" for w in WS))
    for c in comps:
        X = data[c]
        means = X.mean(axis=0)
        bm = X[idx].mean(axis=1)              # B x n_W
        total = bm[:, -1] - bm[:, 0]
        total_ci = [float(np.percentile(total, 2.5)),
                    float(np.percentile(total, 97.5))]
        # slope per 10 W points, bootstrap on cell means
        wc = (warr - warr.mean()) / 10.0
        slopes = (bm @ wc) / (wc @ wc)
        slope_ci = [float(np.percentile(slopes, 2.5)),
                    float(np.percentile(slopes, 97.5))]
        rng_range = float(means.max() - means.min())
        rho = float(spearmanr(warr, means).statistic)
        deltas = np.diff(means)
        entry = {'means': [float(x) for x in means],
                 'deltas': [float(x) for x in deltas],
                 'total_change': float(means[-1] - means[0]),
                 'total_ci': total_ci,
                 'slope_per10': float(np.polyfit(warr / 10, means, 1)[0]),
                 'slope_ci': slope_ci, 'range': rng_range,
                 'spearman': rho}
        if c in FORM:
            tol = TOL[c]
            if rng_range <= tol and abs(entry['total_change']) <= tol:
                cls = 'CONST'
            elif abs(rho) >= 0.90 and (total_ci[0] > 0 or total_ci[1] < 0):
                cls = 'MONOTONA PROMJENA'
            else:
                cls = 'REORGANIZACIJA'
            entry['class'] = cls
            # normalized change vs perm null at W85 + R(W) diagnostics
            perm85 = float(perm[c][85].mean())
            denom = means[0] - perm85
            entry['perm85_mean'] = perm85
            entry['normalized_change'] = float(
                (means[-1] - means[0]) / denom) if abs(denom) > 1e-9 else None
            entry['R_perm'] = {}
            for w in PERM_WS:
                j = WS.index(w)
                pw = float(perm[c][w].mean())
                d = means[0] - pw
                entry['R_perm'][str(w)] = {
                    'F': float(means[j]), 'F_perm': pw,
                    'R': float((means[j] - pw) / d) if abs(d) > 1e-9 else None}
        out[c] = entry
        print(f"{c:22s} " + " ".join(f"{m:.3f}" for m in means))
        print(f"{'':22s} total {entry['total_change']:+.3f} "
              f"CI[{total_ci[0]:+.3f},{total_ci[1]:+.3f}] "
              f"slope/10 {entry['slope_per10']:+.3f} "
              f"CI[{slope_ci[0]:+.3f},{slope_ci[1]:+.3f}] "
              f"range {rng_range:.3f} rho {rho:+.3f} "
              + entry.get('class', ''))
        if c in FORM:
            print(f"{'':22s} perm85 {entry['perm85_mean']:.3f} "
                  f"norm_change {entry['normalized_change']:+.3f} "
                  "R(W): " + " ".join(
                      f"W{w:g} F={entry['R_perm'][str(w)]['F']:.3f} "
                      f"perm={entry['R_perm'][str(w)]['F_perm']:.3f} "
                      f"R={entry['R_perm'][str(w)]['R']:.3f}"
                      for w in PERM_WS))
    return {'k': k, 'components': out}

def main():
    print('LI-5 form invariance, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon')
    res = {k: analyze(k) for k in (8, 16)}
    all_const = all(res[k]['components'][c]['class'] == 'CONST'
                    for k in (8, 16) for c in FORM)
    slower = all(
        abs(res[k]['components'][c]['normalized_change']) < 0.5
        for k in (8, 16) for c in FORM) and all(
        abs(res[k]['components'][c]['total_change']) >= 0.5
        for k in (8, 16) for c in CONTENT)
    verdict = ('FORMA INVARIJANTA (sve CONST oba k)' if all_const
               else 'FORMA SE MIJENJA SPORIJE OD SADRZAJA' if slower
               else 'REORGANIZACIJA / nema invarijante')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    for c in FORM:
        print(c, [res[k]['components'][c]['class'] for k in (8, 16)])
    print(f"LI-5: {verdict}")
    json.dump({'results': res, 'verdict': verdict},
              open(f'{HERE}/rezultati_li5_form_invariance.json', 'w'),
              indent=1, default=str)

if __name__ == '__main__':
    main()
