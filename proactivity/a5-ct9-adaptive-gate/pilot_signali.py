#!/usr/bin/env python3
"""CT-9 PILOT (odvojeni seedovi, NIJE test): interni signali za
dizajn adaptivnog eps-gatea. Pilot BASE=2026123000, test ce biti
2026124000 (bez preklapanja). Prijedlog, nije kanon."""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct8_eq_primary as CT8
import test_a5_ct4_motif_decomposition as CT4

CT8.BASE_SEED = 2026123000
EPS_GRID = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15]


def run_rep(args):
    k, rep = args
    dr = CT8.base_draws(k, rep)
    out = {'k': k, 'rep': rep, 'cells': {}}
    for truth in CT8.TRUTHS:
        out['cells'][truth] = {}
        for env in CT8.ENVS:
            d, envB, Xtr, ytr, evals, decoy_corr = CT8.dataset(k, truth, env, dr)
            cand, generated = CT4.build_candidates(k, d, envB, truth)
            pool = CT8.BitPool(cand, 2 + k)
            score = pool.errA0 + 0.10 * pool.corrpen0
            order = pool.seq_order[np.argsort(score[pool.seq_order], kind='mergesort')]
            leader = int(order[0])
            gaps = score - score[leader]
            gs = np.sort(gaps)
            equiv_idx = np.where(pool.equiv > 0.5)[0]
            cell = {
                'pool_size': int(len(cand)),
                'leader_size': float(pool.size[leader]),
                'leader_score': float(score[leader]),
                'pool_min_size': float(pool.size.min()),
                'gap_equiv_min': float(gaps[equiv_idx].min()) if len(equiv_idx) else None,
                'size_equiv_min': float(pool.size[equiv_idx].min()) if len(equiv_idx) else None,
                'gap_quantiles': {q: float(np.quantile(gs, float(q)))
                                  for q in ('0.01', '0.02', '0.05', '0.1', '0.2', '0.3', '0.5')},
                'hist_0005': [int(((gaps >= i * 0.005) & (gaps < (i + 1) * 0.005)).sum())
                              for i in range(30)],
                'by_eps': {},
            }
            for eps in EPS_GRID:
                q = gaps <= eps
                cell['by_eps'][f'{eps:g}'] = {
                    'Q': int(q.sum()),
                    'min_size_q': float(pool.size[q].min()),
                    'equiv_in': bool(pool.equiv[q].max() > 0.5),
                }
            # gap najmanjih kandidata (size <= pool_min+2)
            small = pool.size <= pool.size.min() + 2
            cell['n_small'] = int(small.sum())
            cell['gap_small_min'] = float(gaps[small].min())
            cell['gap_small_q25'] = float(np.quantile(gaps[small], 0.25))
            out['cells'][truth][env] = cell
    return out


if __name__ == '__main__':
    reps_n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    for k in (8, 16):
        with Pool(4) as p:
            reps = p.map(run_rep, [(k, r) for r in range(reps_n)])
        json.dump(reps, open(f'pilot_k{k}.json', 'w'))
        for truth in CT8.TRUTHS:
            for env in CT8.ENVS:
                cells = [r['cells'][truth][env] for r in reps]
                def med(f):
                    vals=[f(c) for c in cells if f(c) is not None]
                    return float(np.median(vals)) if vals else float('nan')
                print(f"k{k} {truth} {env}: pool={med(lambda c: c['pool_size']):.0f} "
                      f"lead_sz={med(lambda c: c['leader_size']):.0f} "
                      f"pool_min_sz={med(lambda c: c['pool_min_size']):.0f} "
                      f"eq_gap={med(lambda c: c['gap_equiv_min']):.3f} "
                      f"eq_sz={med(lambda c: c['size_equiv_min']):.0f} "
                      f"n_small={med(lambda c: c['n_small']):.0f} "
                      f"gap_small_min={med(lambda c: c['gap_small_min']):.3f}")
                print('   Q@eps  ', {e: int(med(lambda c, e=e: c['by_eps'][e]['Q']))
                                      for e in ('0.01', '0.02', '0.03', '0.05', '0.1')})
                print('   minsz@ ', {e: med(lambda c, e=e: c['by_eps'][e]['min_size_q'])
                                      for e in ('0.01', '0.02', '0.03', '0.05', '0.1')})
                print('   eqin@  ', {e: round(float(np.mean([c['by_eps'][e]['equiv_in']
                                      for c in cells])), 2)
                                      for e in ('0.01', '0.02', '0.03', '0.05', '0.1')})
                hist = np.median([c['hist_0005'] for c in cells], axis=0)
                print('   hist.005 med:', [int(x) for x in hist[:20]])
