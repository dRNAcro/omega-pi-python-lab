#!/usr/bin/env python3
"""CT-10 pilot2: samo pool_equiv/non-minimalnost kandidata za A
konstrukcije, odvojeni seedovi, 24 rep/k. Nije rezultat; izbor
konstrukcije ne smije ovisiti o SIZE ishodu."""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_a5_ct10_size_package as CT10

CT10.CONSTRUCTIONS = {
    'P_AND3': ('AND3', ('and', 'or', 'not'), False, 'A'),
    'P_AND4': ('AND4', ('and', 'or', 'not'), False, 'A'),
    'P_ANDOR4': ('ANDOR4', ('and', 'or', 'not'), False, 'A'),
    'P_ORAND4': ('ORAND4', ('and', 'or', 'not'), False, 'A'),
    'P_MAJ3': ('MAJ3', ('and', 'or', 'not'), False, 'A'),
    'P_ANDOR3': ('ANDOR3', ('and', 'or', 'not'), False, 'A'),
}
CT10.SEARCHES = {}
for _c, (_t, _ops, _trap, _sub) in CT10.CONSTRUCTIONS.items():
    CT10.SEARCHES.setdefault((_t, _ops), []).append(_c)

if __name__ == '__main__':
    for k in (8, 16):
        with Pool(4) as p:
            reps = p.map(CT10.run_rep,
                         [(k, r, CT10.PILOT_BASE + 777) for r in range(24)])
        json.dump(CT10.CT8.sanitize(reps),
                  open(f'{CT10.HERE}/cache_pilot2_k{k}.json', 'w'))
        rng = np.random.default_rng(1)
        res = CT10.analyze(k, reps, rng)
        for name in CT10.CONSTRUCTIONS:
            for env in CT10.ENVS:
                co = res[name][env]
                print(k, name, env, 'pool_eq', round(co['pool_equiv_rate'], 3),
                      'eqsz', co['equiv_size_min_median'],
                      'diff', co['equiv_size_diff_median'],
                      'rank', None if co['equiv_size_rank_median'] is None
                      else round(co['equiv_size_rank_median'], 3),
                      'pool_min', co['pool_min_median'],
                      'gap_eq', None if co['gap_equiv_median'] is None
                      else round(co['gap_equiv_median'], 3), flush=True)
