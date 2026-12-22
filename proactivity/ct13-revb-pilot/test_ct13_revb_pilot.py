#!/usr/bin/env python3
"""
CT-13 Rev B pilot konstrukcije Q1 top-m. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7. Danijel odobrio
Rev B protokol AR165. Pilot NE donosi EQ presudu; EQ se u
ovom pilotu uopce ne racuna i m se ne bira po EQ ishodu.
Kriteriji zakljucani u ovom docstringu PRIJE izvedbe.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026136000, AND2/XOR2/ANDOR4/ORAND4, OLD/NEW,
zamrznuti poolovi (generacija errA+0.008*size, CT-11 G1).
Q1-P0REF top-m: OFF/errA ranking leksikografski (errA, seq),
equiv samo naknadna evaluacija definiranosti, nikad konstrukcija.
Varijante unaprijed: fiksni m {4,8,16,32,64} i udio poola
ceil(frac*pool) frac {0.01,0.025,0.05,0.10}.
P scoreovi za dijagnostiku: OFF errA, CP errA+0.10*CP,
ENV errA+lambda_R*R (4 okoline agree {0.90,0.70,0.50,0.30},
lambda_R medijan-izjednacavanje s CP, dodatni budzet iskazan).

MJERE po varijanti/k/okolina/istina: udio poola, selektivnost
(1-udio), equiv_in_Q1|pool definiranost deskriptivno,
score sd/raspon OFF/CP/ENV unutar Q1, promjena lidera
CP/ENV vs OFF unutar Q1, Jaccard Q1(OFF top-m) vs Q1(CP top-m)
i vs Q0 OFF eps=0.02, both_in definiranost (equiv u Q1 i u
Q0 CP eps=0.02, uvjetno pool_equiv), tie na granici top-m.

KRITERIJ IZBORA m (zakljucan): varijanta prolazi k ako makro
srednji udio poola <=0.25 I equiv_in_Q1|pool >=0.50 I srednji
score sd OFF>0 i CP>0. Preporuka: medu varijantama koje
prolaze OBA k, najmanji prosjecni udio poola preko k
(najselektivnija). Ako nijedna ne prolazi oba k, presuda:
konstrukcija neostvariva u tom obliku. Bez EQ.

Z predselekcijska statistika (bez EQ/equiv/odabira):
gap kvantili sortiranog errA (q10/q25/q50/q75/q90),
gap leader-drugi, logQ OFF eps=0.02, leader errA, leader size,
pool size. Izvedivost: udio nedostajucih, rasponi, sd.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct13-pilot')
import test_a5_ct13_pilot as CT13
CT13.BASE = 2026136000
BASE = CT13.BASE; REPS = 200
TRUTHS = CT13.TRUTHS; ENVS = CT13.ENVS
CT10, CT11, CT8, PILOT = CT13.CT10, CT13.CT11, CT13.CT8, CT13.PILOT
HERE = os.path.dirname(os.path.abspath(__file__))
FIXED = [4, 8, 16, 32, 64]
FRACS = [0.01, 0.025, 0.05, 0.10]
VARIANTS = [f'm{m}' for m in FIXED] + [f'frac{f}' for f in FRACS]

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
    order_cp = np.lexsort((seq, scores['CP']))
    leader_off = int(order_off[0])
    q0_off = set(int(x) for x in np.where(errA <= errA[leader_off] + 0.02)[0])
    leader_cp = int(order_cp[0]); sc_cp = scores['CP']
    q0_cp = set(int(x) for x in np.where(sc_cp <= sc_cp[leader_cp] + 0.02)[0])
    pool_equiv = bool(equiv.any())
    variants = {}
    for name in VARIANTS:
        if name.startswith('frac'):
            m = max(1, int(math.ceil(float(name[4:]) * n)))
        else:
            m = min(int(name[1:]), n)
        q1 = order_off[:m]; q1_set = set(int(x) for x in q1)
        q1_cp_set = set(int(x) for x in order_cp[:m])
        def jac(a, b):
            return len(a & b) / len(a | b) if a | b else 1.0
        leaders = {P: int(q1[np.lexsort((seq[q1], scores[P][q1]))[0]]) for P in scores}
        variants[name] = {
            'm': int(m), 'frac_pool': m / n, 'selectivity': 1 - m / n,
            'pool_equiv': pool_equiv,
            'equiv_in_Q1': bool(equiv[q1].any()),
            'both_in_Q1_Q0CP': bool(any(equiv[i] for i in q1_set & q0_cp)),
            'both_in_Q1_Q0OFF': bool(any(equiv[i] for i in q1_set & q0_off)),
            'sd_OFF': float(np.std(scores['OFF'][q1])),
            'sd_CP': float(np.std(scores['CP'][q1])),
            'sd_ENV': float(np.std(scores['ENV'][q1])),
            'range_OFF': float(np.ptp(scores['OFF'][q1])),
            'range_CP': float(np.ptp(scores['CP'][q1])),
            'range_ENV': float(np.ptp(scores['ENV'][q1])),
            'leader_change_CP': bool(leaders['CP'] != leaders['OFF']),
            'leader_change_ENV': bool(leaders['ENV'] != leaders['OFF']),
            'jaccard_CPtopm': jac(q1_set, q1_cp_set),
            'jaccard_Q0OFF': jac(q1_set, q0_off),
            'tie_boundary': bool(m < n and errA[order_off[m-1]] == errA[order_off[m]]),
        }
    sorted_err = np.sort(errA); gaps = np.diff(sorted_err)
    z = {
        'gap_q10': float(np.quantile(gaps, .10)), 'gap_q25': float(np.quantile(gaps, .25)),
        'gap_q50': float(np.quantile(gaps, .50)), 'gap_q75': float(np.quantile(gaps, .75)),
        'gap_q90': float(np.quantile(gaps, .90)),
        'gap_leader_second': float(sorted_err[1] - sorted_err[0]) if n > 1 else None,
        'logQ_off_eps002': float(math.log(len(q0_off))),
        'leader_errA': float(errA[leader_off]), 'leader_size': float(size[leader_off]),
        'pool_size': float(n),
    }
    return {'variants': variants, 'z': z, 'pool_size': n, 'pool_equiv': pool_equiv}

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
    for f in ['m','frac_pool','selectivity','sd_OFF','sd_CP','sd_ENV','range_OFF','range_CP','range_ENV','leader_change_CP','leader_change_ENV','jaccard_CPtopm','jaccard_Q0OFF','tie_boundary']:
        out[f] = float(np.mean([float(x[f]) for x in rows]))
    out['frac_pool_median'] = float(np.median([x['frac_pool'] for x in rows]))
    for f in ['equiv_in_Q1','both_in_Q1_Q0CP','both_in_Q1_Q0OFF']:
        out[f + '_given_pool'] = float(np.mean([float(x[f]) for x in cond])) if cond else None
    out['pass'] = bool(out['frac_pool'] <= 0.25 and (out['equiv_in_Q1_given_pool'] or 0) >= 0.50 and out['sd_OFF'] > 0 and out['sd_CP'] > 0)
    return out

def z_agg(recs):
    rows = [r['cells'][e][t]['z'] for r in recs for e in ENVS for t in TRUTHS]
    out = {}
    for f in rows[0]:
        vs = [x[f] for x in rows if x[f] is not None and np.isfinite(x[f])]
        out[f] = {'missing_frac': 1 - len(vs)/len(rows), 'mean': float(np.mean(vs)),
                  'sd': float(np.std(vs)), 'min': float(np.min(vs)), 'max': float(np.max(vs))}
    return out

def main():
    quick = '--quick' in sys.argv; reps_n = 2 if quick else REPS
    print('CT-13 Rev B pilot Q1 top-m, stvarno, prijedlog nije kanon' + (' [QUICK]' if quick else ''), flush=True)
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
                      'z': z_agg(reps),
                      'pool_size_mean': float(np.mean([r['cells'][e][t]['pool_size'] for r in reps for e in ENVS for t in TRUTHS])),
                      'pool_equiv_rate': float(np.mean([r['cells'][e][t]['pool_equiv'] for r in reps for e in ENVS for t in TRUTHS]))}
        for v in VARIANTS:
            a = results[k]['variants'][v]['macro']
            print(f"k{k} {v} m={a['m']:.1f} frac={a['frac_pool']:.3f} defin={a['equiv_in_Q1_given_pool']:.3f} both={a['both_in_Q1_Q0CP_given_pool']:.3f} sdCP={a['sd_CP']:.4f} leadCP={a['leader_change_CP']:.3f} jacCP={a['jaccard_CPtopm']:.3f} pass={a['pass']}", flush=True)
    passing = [v for v in VARIANTS if results[8]['variants'][v]['macro']['pass'] and results[16]['variants'][v]['macro']['pass']]
    rec = min(passing, key=lambda v: (results[8]['variants'][v]['macro']['frac_pool'] + results[16]['variants'][v]['macro']['frac_pool'])/2) if passing else None
    results['passing_both_k'] = passing; results['recommendation'] = rec
    results['design'] = {'reps_per_k': reps_n, 'base': BASE, 'variants': VARIANTS, 'eq_computed': False}
    print('PASSING', passing, 'REC', rec, flush=True)
    if not quick:
        json.dump(CT8.sanitize(results), open(f'{HERE}/rezultati_ct13_revb_pilot.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
