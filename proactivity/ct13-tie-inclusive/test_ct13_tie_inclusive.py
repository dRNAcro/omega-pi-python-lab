#!/usr/bin/env python3
"""
CT-13 tie-inclusive Q1 pilot. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. Kontekst AR165-AR166, Rev B
pilot frac0.05/0.10, tie na granici 0.92-0.99.
EQ nije presuda i u ovom pilotu se ne racuna; varijanta se
ne bira po EQ; equiv samo naknadna evaluacija definiranosti.
Kriteriji zakljucani u ovom docstringu PRIJE izvedbe.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026138000, AND2/XOR2/ANDOR4/ORAND4, OLD/NEW,
zamrznuti poolovi (generacija errA+0.008*size, CT-11 G1).
Q1-P0REF tie-inclusive: m0=ceil(frac*pool), frac {0.05,0.10};
prag = errA kandidata na poziciji m0 u OFF/errA rankingu
( errA, seq); SVI kandidati s errA <= prag ulaze, m slucajan.
Usporedba: top-m seq rezanje istih frac na istim poolovima.
P scoreovi dijagnostika: OFF errA, CP errA+0.10*CP,
ENV errA+lambda_R*R (dodatni budzet iskazan).

MJERE po varijanti/k/okolina/istina: velicina kvoruma
raspodjela (sredina/medijan/IQR/min/max), udio poola,
udio celija s udjelom >0.25, tie-mass (broj na pragu / pool
i / kvorum, visak iznad m0), equiv_in_Q1|pool definiranost,
both_in (Q1 i Q0 CP eps=0.02, uvjetno pool_equiv),
score sd OFF/CP/ENV, lider promjena CP/ENV vs OFF,
Jaccard vs top-m iste frac i vs Q0 OFF/CP eps=0.02,
stabilnost OLD/NEW (definiranost i udio po okolini).

KRITERIJ PROLAZA (zakljucan, isti kao Rev B): makro srednji
udio poola <=0.25 I equiv_in_Q1|pool >=0.50 I score sd
OFF>0 i CP>0, OBA k. Dodatno obvezno prijaviti OLD k16
definiranost i udio celija >0.25. Preporuka bez EQ:
najselektivnija prolazna tie-inclusive varijanta; ako
nijedna ne prolazi oba k, konstrukcija neostvariva u tom
obliku. Bez EQ.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct13-pilot')
import test_a5_ct13_pilot as CT13
CT13.BASE = 2026138000
BASE = CT13.BASE; REPS = 200
TRUTHS = CT13.TRUTHS; ENVS = CT13.ENVS
CT10, CT11, CT8, PILOT = CT13.CT10, CT13.CT11, CT13.CT8, CT13.PILOT
HERE = os.path.dirname(os.path.abspath(__file__))
FRACS = [0.05, 0.10]
VARIANTS = [f'tie_frac{f}' for f in FRACS] + [f'top_frac{f}' for f in FRACS]

def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0

def run_cell(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    cand, gen = CT13.build_candidates_beam(k, d, envB, truth, acorr, CT13.BEAMS[k])
    arr = PILOT.cand_arrays(cand)
    errA, cp, size = arr['errA'], arr['cp'], arr['size']
    equiv = arr['equiv'] > 0.5
    seq = np.array([c['seq'] for c in cand])
    R = CT13.robust_R(cand, nc + k, CT13.env_datasets(k, rep, truth, env))
    med_R = float(np.median(R))
    lam = 0.10 * float(np.median(cp)) / med_R if med_R > 0 else 0.0
    scores = {'OFF': errA, 'CP': errA + 0.10 * cp, 'ENV': errA + lam * R}
    n = len(cand)
    order_off = np.lexsort((seq, errA))
    leader_off = int(order_off[0])
    q0_off = set(int(x) for x in np.where(errA <= errA[leader_off] + 0.02)[0])
    sc_cp = scores['CP']; leader_cp = int(np.lexsort((seq, sc_cp))[0])
    q0_cp = set(int(x) for x in np.where(sc_cp <= sc_cp[leader_cp] + 0.02)[0])
    pool_equiv = bool(equiv.any())
    variants = {}
    for frac in FRACS:
        m0 = max(1, int(math.ceil(frac * n)))
        thresh = errA[order_off[m0 - 1]]
        tie_idx = np.where(errA <= thresh)[0]
        top_idx = order_off[:m0]
        n_tie_at_thresh = int(np.sum(errA == thresh))
        for kind, q1 in (('tie', tie_idx), ('top', top_idx)):
            name = f'{kind}_frac{frac}'
            q1_set = set(int(x) for x in q1)
            top_set = set(int(x) for x in top_idx)
            leaders = {P: int(q1[np.lexsort((seq[q1], scores[P][q1]))[0]]) for P in scores}
            variants[name] = {
                'm0': int(m0), 'm': int(len(q1)), 'frac_pool': len(q1) / n,
                'share_gt_025': bool(len(q1) / n > 0.25),
                'thresh_errA': float(thresh),
                'tie_at_thresh': n_tie_at_thresh,
                'tie_mass_pool': n_tie_at_thresh / n,
                'tie_mass_quorum': n_tie_at_thresh / len(q1),
                'excess_over_m0': int(len(q1) - m0),
                'pool_equiv': pool_equiv,
                'equiv_in_Q1': bool(equiv[q1].any()),
                'both_in_Q1_Q0CP': bool(any(equiv[i] for i in q1_set & q0_cp)),
                'both_in_Q1_Q0OFF': bool(any(equiv[i] for i in q1_set & q0_off)),
                'sd_OFF': float(np.std(scores['OFF'][q1])),
                'sd_CP': float(np.std(scores['CP'][q1])),
                'sd_ENV': float(np.std(scores['ENV'][q1])),
                'leader_change_CP': bool(leaders['CP'] != leaders['OFF']),
                'leader_change_ENV': bool(leaders['ENV'] != leaders['OFF']),
                'jaccard_topm': jac(q1_set, top_set),
                'jaccard_Q0OFF': jac(q1_set, q0_off),
                'jaccard_Q0CP': jac(q1_set, q0_cp),
            }
    return {'variants': variants, 'pool_size': n, 'pool_equiv': pool_equiv}

def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    return {'k': k, 'rep': rep, 'cells': {e: {t: run_cell(k, rep, t, e, draws[CT10.TRUTHS[t][0]]) for t in TRUTHS} for e in ENVS}}

def agg(recs, variant, env=None, truth=None):
    rows = []
    for r in recs:
        for e in ([env] if env else ENVS):
            for t in ([truth] if truth else TRUTHS):
                rows.append(r['cells'][e][t]['variants'][variant])
    cond = [x for x in rows if x['pool_equiv']]
    out = {'n_cells': len(rows), 'n_pool_equiv': len(cond)}
    for f in ['m0','m','frac_pool','share_gt_025','thresh_errA','tie_at_thresh','tie_mass_pool','tie_mass_quorum','excess_over_m0','sd_OFF','sd_CP','sd_ENV','leader_change_CP','leader_change_ENV','jaccard_topm','jaccard_Q0OFF','jaccard_Q0CP']:
        out[f] = float(np.mean([float(x[f]) for x in rows]))
    for f in ['m','frac_pool','excess_over_m0']:
        vs = [float(x[f]) for x in rows]
        out[f + '_median'] = float(np.median(vs))
        out[f + '_q25'] = float(np.quantile(vs, .25))
        out[f + '_q75'] = float(np.quantile(vs, .75))
        out[f + '_min'] = float(np.min(vs)); out[f + '_max'] = float(np.max(vs))
    for f in ['equiv_in_Q1','both_in_Q1_Q0CP','both_in_Q1_Q0OFF']:
        out[f + '_given_pool'] = float(np.mean([float(x[f]) for x in cond])) if cond else None
    out['pass'] = bool(out['frac_pool'] <= 0.25 and (out['equiv_in_Q1_given_pool'] or 0) >= 0.50 and out['sd_OFF'] > 0 and out['sd_CP'] > 0)
    return out

def main():
    quick = '--quick' in sys.argv; reps_n = 2 if quick else REPS
    print('CT-13 tie-inclusive Q1 pilot, stvarno, prijedlog nije kanon' + (' [QUICK]' if quick else ''), flush=True)
    results = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache)); print(f'k={k} cache {len(reps)}', flush=True)
        done = {r['rep'] for r in reps}; todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(run_rep, [(k, r) for r in todo[s:s+step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick: json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps = [r for r in reps if r['rep'] < reps_n]
        results[k] = {'variants': {v: {'macro': agg(reps, v),
                                       'per_env': {e: agg(reps, v, env=e) for e in ENVS},
                                       'per_truth': {t: agg(reps, v, truth=t) for t in TRUTHS}} for v in VARIANTS},
                      'pool_size_mean': float(np.mean([r['cells'][e][t]['pool_size'] for r in reps for e in ENVS for t in TRUTHS])),
                      'pool_equiv_rate': float(np.mean([r['cells'][e][t]['pool_equiv'] for r in reps for e in ENVS for t in TRUTHS]))}
        for v in VARIANTS:
            a = results[k]['variants'][v]['macro']
            old = results[k]['variants'][v]['per_env'].get('OLD', {})
            print(f"k{k} {v} m={a['m']:.1f} med={a['m_median']:.0f} frac={a['frac_pool']:.3f} gt025={a['share_gt_025']:.3f} defin={a['equiv_in_Q1_given_pool']:.3f} both={a['both_in_Q1_Q0CP_given_pool']:.3f} tiemassQ={a['tie_mass_quorum']:.3f} excess={a['excess_over_m0']:.1f} jacTop={a['jaccard_topm']:.3f} sdCP={a['sd_CP']:.4f} OLDdefin={old.get('equiv_in_Q1_given_pool', float('nan')):.3f} pass={a['pass']}", flush=True)
    passing = [v for v in VARIANTS if v.startswith('tie') and results[8]['variants'][v]['macro']['pass'] and results[16]['variants'][v]['macro']['pass']]
    rec = min(passing, key=lambda v: (results[8]['variants'][v]['macro']['frac_pool'] + results[16]['variants'][v]['macro']['frac_pool'])/2) if passing else None
    results['passing_both_k_tie'] = passing; results['recommendation'] = rec
    results['design'] = {'reps_per_k': reps_n, 'base': BASE, 'variants': VARIANTS, 'eq_computed': False}
    print('PASSING_TIE', passing, 'REC', rec, flush=True)
    if not quick:
        json.dump(CT8.sanitize(results), open(f'{HERE}/rezultati_ct13_tie_inclusive.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
