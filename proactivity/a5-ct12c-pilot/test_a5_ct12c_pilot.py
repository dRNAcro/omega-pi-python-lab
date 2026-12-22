#!/usr/bin/env python3
"""
CT-12C pilot podatkovne inverzije. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. Kriteriji zakljucani PRIJE izvedbe.
Kontekst AR153-AR158, CT-12A pilot (signalno identificirano,
podatkovno neidentificirano za NEW/WEAK), CT-12B STAB degeneracija.

CILJ: ostvarivost STVARNE podatkovne inverzije D_CP bez oracle
signalne zamjene (nema B_SWAP) i bez biranja konstrukcija po EQ.
Pilot NE donosi EQ presudu; DeltaEQ se ne mjeri.

DIZAJN: 100 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026130000, AND2/XOR2/ANDOR4/ORAND4, zamrznuti poolovi
(generacija errA+0.008*size, CT-11 G1 aparat). A=OLD mamci
kopiraju oznaku agree=0.90.
B podatkovne konstrukcije (strukturno, neovisno o ishodima):
 B_NEW: mamci kopiraju latentni Z agree=0.90 (sidro CT-12A).
 B_AGREE75/65/55: mamci kopiraju oznaku slabije (agree sweep).
 B_CAUSALCOPY90/75: mamac j kopira uzrocnu x_{j mod nc},
   agree 0.90/0.75 (kompozitna funkcija se moze rekonstruirati
   iz mamaca, acorr mamaca <= uzrocni).
 B_MIX_HALF: pola mamaca kopira oznaku 0.90, pola latentni Z 0.90.
 B_COMPOSITE_MAJ75: mamac = vecina 3 kopije oznake agree=0.75
   (stupci ud j,j+1,j+2 ciklicki).
 B_COMPOSITE_AND: mamac = kopija oznake(0.90) AND kopija
   uzrocne x_{j mod nc}(0.90).
 B_BIASED_Z: uzrocne varijable korelirane (zajednicki bit s
   vjerojatnoscu 0.75, inace nezavisne), mamci latentni Z 0.90.
 B_BIASED_CC75: pristrane uzrocne + mamci kopiraju uzrocne 0.75.
B_MATCH_NEW / B_MATCH_CC75: NIJE podatkovna okolina nego
 reponderiranje kandidata B_NEW / B_CAUSALCOPY75 poola na A
 joint (errA bin x size bin x equiv) tezine sredine 1; izvijesta
 se zasebno i NE racuna se kao podatkovna ostvarivost.
 Nepokrivena A masa (stratum bez B kandidata) prijavljuje se.

KRITERIJI (zakljucano; kontrole PO ISTINI, ne samo makro):
K1 po istini: |pool_equiv_B-A|<=0.05; rel. pool size<=0.10;
  SMD errA<=0.10; SMD size<=0.10. Prolaz k = sve 4 istine.
K2 po istini: TV joint hist (errA [0,.05,.1,.2,.35,1] x size
  [1,3,5,7,10,inf]) equiv<=0.15 i non-equiv<=0.15; razlika
  percentila ranga najboljeg ekvivalenta (OFF errA)<=0.10;
  |log(Q_OFF_B/Q_OFF_A)| eps=0.02 <=0.35; |equiv_frac razlika|
  <=0.02. Prolaz k = sve 4 istine.
K3: makro D_A*D_B<0, |D_B|>=0.10, inverzija predznaka D_CP u
  >=3/4 istine; D_quorum eps=0.01 (OFF kvorum errA<=min+0.01):
  makro D_Q^A<0<D_Q^B, |D_Q^B|>=0.05, lokalna inverzija >=3/4
  istine, MD definiranost p_def>=0.25 u sve 4 istine
  (n_def>=25/100; D_Q nedefiniran bez equiv ili non-equiv u
  kvorumu, ne imputira se).
Podatkovna ostvarivost: K1+K2+K3 na oba k za podatkovnu B.
Ako nijedna: neidentificirano u aparatu, ne poraz CorrPena.
Rev limiti predlazu se samo iz pilota, bez EQ.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct11-corrpen-isolation')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct10-size-package')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct11_corrpen_isolation as CT11
CT10 = CT11.CT10; CT8 = CT11.CT8; CT4 = CT11.CT4; M = CT11.M

BASE = 2026130000
REPS = int(os.environ.get('REPS', '100'))
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_B = ['B_NEW', 'B_AGREE75', 'B_AGREE65', 'B_AGREE55',
          'B_CAUSALCOPY90', 'B_CAUSALCOPY75', 'B_MIX_HALF',
          'B_COMPOSITE_MAJ75', 'B_COMPOSITE_AND',
          'B_BIASED_Z', 'B_BIASED_CC75']
MATCH_B = ['B_MATCH_NEW', 'B_MATCH_CC75']


def make_dataset(Xtr, ytr, lab, nc, k, envB):
    lit, ym, full = CT4.masks_of(Xtr.tolist(), ytr.tolist(), nc + k)
    clean = 0
    for i, v in enumerate(lab):
        if v: clean |= 1 << i
    return {'lit': lit, 'ym': ym, 'full': full, 'clean': clean}, envB


def spur_copy(target_cols, ud, agree):
    return np.where(ud < agree, target_cols, 1 - target_cols)


def build_X(name, k, truth, dr, rep):
    nc, f, py = CT10.TRUTHS[truth]
    xc = dr['xc_tr']; lab = f(xc)
    z = (dr['uz_tr'] < py).astype(int)
    ud = dr['ud_tr']
    causal_cols = xc[:, [j % nc for j in range(k)]]
    if name == 'A_OLD':
        X = CT8.make_X(xc, ud, lab, 0.90)
    elif name == 'B_NEW':
        X = CT8.make_X(xc, ud, z, 0.90)
    elif name.startswith('B_AGREE'):
        X = CT8.make_X(xc, ud, lab, int(name[-2:]) / 100)
    elif name.startswith('B_CAUSALCOPY'):
        spur = spur_copy(causal_cols, ud, int(name[-2:]) / 100)
        X = np.hstack([xc, spur]).astype(int)
    elif name == 'B_MIX_HALF':
        spur = np.empty_like(ud, dtype=int)
        half = k // 2
        spur[:, :half] = spur_copy(np.repeat(lab[:, None], half, 1),
                                   ud[:, :half], 0.90)
        spur[:, half:] = spur_copy(np.repeat(z[:, None], k - half, 1),
                                   ud[:, half:], 0.90)
        X = np.hstack([xc, spur]).astype(int)
    elif name == 'B_COMPOSITE_MAJ75':
        copies = [spur_copy(np.repeat(lab[:, None], k, 1),
                            np.roll(ud, -s, axis=1), 0.75) for s in range(3)]
        spur = (sum(copies) >= 2).astype(int)
        X = np.hstack([xc, spur]).astype(int)
    elif name == 'B_COMPOSITE_AND':
        spur = (spur_copy(np.repeat(lab[:, None], k, 1), ud, 0.90)
                & spur_copy(causal_cols, np.roll(ud, -1, axis=1), 0.90))
        X = np.hstack([xc, spur]).astype(int)
    elif name in ('B_BIASED_Z', 'B_BIASED_CC75'):
        rng = np.random.default_rng(BASE + 700000 + 10000 * k + 1000 * nc + rep)
        common = rng.integers(0, 2, size=(len(xc), 1))
        keep = rng.random((len(xc), nc)) < 0.75
        indep = rng.integers(0, 2, size=(len(xc), nc))
        xc = np.where(keep, common, indep).astype(int)
        lab = f(xc)
        causal_cols = xc[:, [j % nc for j in range(k)]]
        if name == 'B_BIASED_Z':
            X = CT8.make_X(xc, ud, z, 0.90)
        else:
            spur = spur_copy(causal_cols, ud, 0.75)
            X = np.hstack([xc, spur]).astype(int)
    else:
        raise ValueError(name)
    y = np.where(dr['un_tr'] < M.LABEL_NOISE, 1 - lab, lab)
    return X, y, lab


def cand_arrays(cand):
    return {'errA': np.array([c['errA'] for c in cand]),
            'size': np.array([c['size'] for c in cand], float),
            'equiv': np.array([c['equiv'] for c in cand], float),
            'cp': np.array([c['corrpen'] for c in cand])}


def hist2d(errA, size, w):
    h, _, _ = np.histogram2d(errA, size, weights=w,
                             bins=[[0, .05, .1, .2, .35, 1.01],
                                   [0, 3, 5, 7, 10, 1e9]])
    p = h / h.sum() if h.sum() else h
    return [float(x) for x in p.ravel()]


def summarize(arr, w=None):
    errA, size, equiv, cp = arr['errA'], arr['size'], arr['equiv'], arr['cp']
    if w is None: w = np.ones(len(errA))
    eq = equiv > 0.5
    order = np.argsort(errA, kind='mergesort')
    leader = order[0]
    def wmean(x, m):
        return float(np.sum(w[m] * x[m]) / np.sum(w[m])) if m.any() and np.sum(w[m]) > 0 else None
    def wsd(x, m):
        mu = wmean(x, m)
        return float(np.sqrt(np.sum(w[m] * (x[m] - mu) ** 2) / np.sum(w[m]))) if mu is not None else None
    allm = np.ones(len(errA), bool)
    q_off = float(np.sum(w[errA <= errA[leader] + 0.02]))
    if eq.any():
        ranks = np.empty(len(errA)); ranks[order] = np.arange(len(errA))
        rankpct = float(ranks[eq].min() / max(len(errA) - 1, 1))
        _a, _b = wmean(cp, eq), wmean(cp, ~eq)
        d_cp = _a - _b if _a is not None and _b is not None else None
    else:
        rankpct = None; d_cp = None
    quorum = errA <= errA[leader] + 0.01
    defined = bool(np.sum(w[quorum & eq]) > 0 and np.sum(w[quorum & ~eq]) > 0)
    d_q = (wmean(cp, quorum & eq) - wmean(cp, quorum & ~eq)) if defined else None
    return {'pool_equiv': bool(eq.any()), 'pool_size': int(len(errA)),
            'equiv_frac': float(np.sum(w[eq]) / np.sum(w)),
            'errA_mean': wmean(errA, allm), 'errA_sd': wsd(errA, allm),
            'size_mean': wmean(size, allm), 'size_sd': wsd(size, allm),
            'd_cp': d_cp, 'd_q': d_q, 'defined': defined,
            'q01': float(np.sum(w[quorum])), 'q_off': q_off,
            'best_eq_rank_pct': rankpct,
            'hist_equiv': hist2d(errA[eq], size[eq], w[eq]) if eq.any() else None,
            'hist_nonequiv': hist2d(errA[~eq], size[~eq], w[~eq])}


def match_weights(arr_b, arr_a):
    def strata(arr):
        eb = np.digitize(arr['errA'], [.05, .1, .2, .35])
        sb = np.digitize(arr['size'], [3, 5, 7, 10])
        return eb * 100 + sb * 10 + arr['equiv'].astype(int)
    sa, sb = strata(arr_a), strata(arr_b)
    w = np.zeros(len(sb)); unmatched = 0.0
    for s in np.unique(sa):
        pa = np.mean(sa == s); pb = np.mean(sb == s)
        if pb > 0:
            w[sb == s] = pa / pb
        else:
            unmatched += pa
    if w.sum() > 0:
        w = w / w.mean()
    return w, float(unmatched)


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for truth in TRUTHS:
        nc = CT10.TRUTHS[truth][0]
        dr = draws[nc]
        _, envB, *_ = CT10.dataset(k, truth, 'OLD', dr)
        cell = {}; arrays = {}
        for name in ['A_OLD'] + DATA_B:
            X, y, lab = build_X(name, k, truth, dr, rep)
            d, _ = make_dataset(X, y, lab, nc, k, envB)
            acorr = CT11.acorr_of(d, nc + k)
            cand, _ = CT11.build_candidates(k, d, envB, truth, acorr, 0.0)
            arr = cand_arrays(cand); arrays[name] = arr
            s = summarize(arr)
            s['acorr_causal'] = float(np.mean(acorr[:nc]))
            s['acorr_spur'] = float(np.mean(acorr[nc:]))
            s['unmatched'] = 0.0
            cell[name] = s
        for name, src in [('B_MATCH_NEW', 'B_NEW'),
                          ('B_MATCH_CC75', 'B_CAUSALCOPY75')]:
            w, unmatched = match_weights(arrays[src], arrays['A_OLD'])
            s = summarize(arrays[src], w)
            s['acorr_causal'] = cell[src]['acorr_causal']
            s['acorr_spur'] = cell[src]['acorr_spur']
            s['unmatched'] = unmatched
            cell[name] = s
        rec['cells'][truth] = cell
    return rec


def agg(recs, k, truth, name):
    cells = [r['cells'][truth][name] for r in recs if r['k'] == k]
    def mean(key):
        vals = [c[key] for c in cells if c[key] is not None]
        return float(np.mean(vals)) if vals else None
    hist_eq = np.mean([c['hist_equiv'] for c in cells if c['hist_equiv']], axis=0) \
        if any(c['hist_equiv'] for c in cells) else None
    hist_ne = np.mean([c['hist_nonequiv'] for c in cells], axis=0)
    return {key: mean(key) for key in
            ['pool_equiv', 'pool_size', 'equiv_frac', 'errA_mean', 'errA_sd',
             'size_mean', 'size_sd', 'd_cp', 'd_q', 'defined', 'q01', 'q_off',
             'best_eq_rank_pct', 'acorr_causal', 'acorr_spur', 'unmatched']} | \
           {'hist_equiv': hist_eq.tolist() if hist_eq is not None else None,
            'hist_nonequiv': hist_ne.tolist()}


def tv(p, q):
    if p is None or q is None: return None
    return float(0.5 * np.sum(np.abs(np.array(p) - np.array(q))))


def fmt(x):
    return 'None' if x is None else f'{x:+.3f}'


def main():
    cache = os.path.join(HERE, f'cache_reps{REPS}.json')
    if os.path.exists(cache):
        recs = json.load(open(cache))
    else:
        tasks = [(k, rep) for k in (8, 16) for rep in range(REPS)]
        with Pool(4) as pool:
            recs = pool.map(run_rep, tasks)
        json.dump(recs, open(cache, 'w'))
    names = DATA_B + MATCH_B
    out = {'reps': REPS, 'base': BASE, 'cells': {}, 'verdicts': {}}
    lines = []
    for k in (8, 16):
        for truth in TRUTHS:
            a = agg(recs, k, truth, 'A_OLD')
            out['cells'][f'k{k}_{truth}_A_OLD'] = a
            lines.append(f"k{k} {truth} A_OLD pool_eq={a['pool_equiv']:.3f} "
                         f"D_CP={fmt(a['d_cp'])} D_Q={fmt(a['d_q'])} "
                         f"p_def={a['defined']:.2f} acorr_c={a['acorr_causal']:.3f} "
                         f"acorr_s={a['acorr_spur']:.3f} Qoff={a['q_off']:.1f}")
            for name in names:
                b = agg(recs, k, truth, name)
                out['cells'][f'k{k}_{truth}_{name}'] = b
                lines.append(f"  {name} pool_eq={b['pool_equiv']:.3f} "
                             f"D_CP={fmt(b['d_cp'])} D_Q={fmt(b['d_q'])} "
                             f"p_def={b['defined']:.2f} acorr_c={b['acorr_causal']:.3f} "
                             f"acorr_s={b['acorr_spur']:.3f} Qoff={b['q_off']:.1f} "
                             f"unmatched={b['unmatched']:.3f}")
    for name in names:
        for k in (8, 16):
            rows = []
            for truth in TRUTHS:
                a = out['cells'][f'k{k}_{truth}_A_OLD']
                b = out['cells'][f'k{k}_{truth}_{name}']
                row = {'truth': truth,
                       'd_pool_equiv': abs(b['pool_equiv'] - a['pool_equiv']),
                       'rel_pool_size': abs(b['pool_size'] - a['pool_size']) / a['pool_size'],
                       'smd_errA': abs(b['errA_mean'] - a['errA_mean']) / max(a['errA_sd'], 1e-9),
                       'smd_size': abs(b['size_mean'] - a['size_mean']) / max(a['size_sd'], 1e-9),
                       'tv_equiv': tv(a['hist_equiv'], b['hist_equiv']),
                       'tv_nonequiv': tv(a['hist_nonequiv'], b['hist_nonequiv']),
                       'd_rankpct': abs(b['best_eq_rank_pct'] - a['best_eq_rank_pct']),
                       'log_q_ratio': abs(np.log(max(b['q_off'], .5) / max(a['q_off'], .5))),
                       'd_equiv_frac': abs(b['equiv_frac'] - a['equiv_frac']),
                       'd_cp_a': a['d_cp'], 'd_cp_b': b['d_cp'],
                       'd_q_a': a['d_q'], 'd_q_b': b['d_q'],
                       'p_def_b': b['defined'], 'unmatched': b['unmatched']}
                row['K1_truth'] = bool(row['d_pool_equiv'] <= 0.05 and
                                       row['rel_pool_size'] <= 0.10 and
                                       row['smd_errA'] <= 0.10 and row['smd_size'] <= 0.10)
                row['K2_truth'] = bool((row['tv_equiv'] or 9) <= 0.15 and
                                       row['tv_nonequiv'] <= 0.15 and
                                       row['d_rankpct'] <= 0.10 and
                                       row['log_q_ratio'] <= 0.35 and
                                       row['d_equiv_frac'] <= 0.02)
                rows.append(row)
            def macro(key):
                vals = [r[key] for r in rows if r[key] is not None]
                return float(np.mean(vals)) if vals else None
            m = {key: macro(key) for key in rows[0]
                 if key not in ('truth', 'K1_truth', 'K2_truth')}
            n_inv = sum(1 for r in rows if r['d_cp_b'] is not None and r['d_cp_a'] * r['d_cp_b'] < 0)
            n_inv_q = sum(1 for r in rows if r['d_q_a'] is not None
                          and r['d_q_b'] is not None and r['d_q_a'] < 0 < r['d_q_b'])
            K1 = all(r['K1_truth'] for r in rows)
            K2 = all(r['K2_truth'] for r in rows)
            K3 = bool(m['d_cp_b'] is not None and m['d_q_b'] is not None and m['d_cp_a'] * m['d_cp_b'] < 0 and abs(m['d_cp_b']) >= 0.10
                      and n_inv >= 3 and m['d_q_a'] < 0 < m['d_q_b']
                      and abs(m['d_q_b']) >= 0.05 and n_inv_q >= 3
                      and all(r['p_def_b'] >= 0.25 for r in rows))
            out['verdicts'][f'{name}_k{k}'] = {
                'macro': m, 'n_inv': n_inv, 'n_inv_q': n_inv_q,
                'K1': K1, 'K2': K2, 'K3': K3, 'rows': rows,
                'class': 'match' if name in MATCH_B else 'data'}
            lines.append(f"{name} k{k}: K1={K1} K2={K2} K3={K3} "
                         f"D_A={fmt(m['d_cp_a'])} D_B={fmt(m['d_cp_b'])} "
                         f"DQ_A={fmt(m['d_q_a'])} DQ_B={fmt(m['d_q_b'])} "
                         f"inv={n_inv}/4 invQ={n_inv_q}/4 "
                         f"maxSMDerr={max(r['smd_errA'] for r in rows):.2f} "
                         f"maxSMDsize={max(r['smd_size'] for r in rows):.2f} "
                         f"maxTVne={max(r['tv_nonequiv'] for r in rows):.3f} "
                         f"maxlogQ={max(r['log_q_ratio'] for r in rows):.2f} "
                         f"minpdef={min(r['p_def_b'] for r in rows):.2f}")
    feasible = [n for n in DATA_B if all(
        out['verdicts'][f'{n}_k{k}']['K1'] and out['verdicts'][f'{n}_k{k}']['K2']
        and out['verdicts'][f'{n}_k{k}']['K3'] for k in (8, 16))]
    out['feasible_data'] = feasible
    lines.append(f"FEASIBLE_DATA={feasible}")
    json.dump(out, open(os.path.join(HERE, 'rezultati_ct12c_pilot.json'), 'w'), indent=1)
    txt = '\n'.join(lines)
    open(os.path.join(HERE, 'rezultati_ct12c_pilot.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
