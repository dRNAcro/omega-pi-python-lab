#!/usr/bin/env python3
"""Tablice iz rezultati_ct10.json za izvjestaj."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(f'{HERE}/rezultati_ct10.json'))
res, verd, holm = d['results'], d['verdict'], d['holm_primary']
print('SUBTESTS', json.dumps(verd['subtests'], indent=1))
print('PACKAGE_PASS', verd['package_pass'])
print('LEAKAGE AUC SIZE eps->NEW')
for k in ('8', '16'):
    print(k, {n: round(v, 3) for n, v in
              res[k]['_leakage_auc_size_eps_to_NEW'].items()})
for k in ('8', '16'):
    print(f'\n=== k={k} ===')
    for name, envs in res[k].items():
        if name.startswith('_'):
            continue
        for env, co in envs.items():
            g = co['gates']
            st = verd['cells'].get(f'k{k}_{name}_{env}', {}).get('status', '-')
            print(f"{name:18s} {env} {st:9s} pool_eq={co['pool_equiv_rate']:.3f} "
                  f"eqsz={co['equiv_size_min_median']} diff={co['equiv_size_diff_median']} "
                  f"rank={co['equiv_size_rank_median'] if co['equiv_size_rank_median'] is None else round(co['equiv_size_rank_median'],3)} "
                  f"gap_eq={co['gap_equiv_median'] if co['gap_equiv_median'] is None else round(co['gap_equiv_median'],3)} "
                  f"cap={co['size_cap_rate']:.3f} floor={co['size_floor_rate']:.3f} "
                  f"inj={co['n_injected_median']} injgap={co['inj_gap_median'] if co['inj_gap_median'] is None else round(co['inj_gap_median'],3)}")
            for gate in ('F001', 'F002', 'F005', 'F010', 'SIZE', 'SIZE_CAP04',
                         'SIZE_CAP05', 'VALLEY', 'SHUF-SIZE', 'RAND-EPS',
                         'ORACLE-ENV'):
                gg = g[gate]
                print(f"   {gate:11s} eps={gg['eps_median']:.3f} Q={gg['Q_median']:.0f} "
                      f"eq_in={gg['equiv_in_rate']:.3f} EQ={gg['equiv']:.3f} "
                      f"spur={gg['uses_spur']:.3f} CF={gg['cf']:.3f} "
                      f"accA={gg['acc_after']:.3f} size={gg['size']:.1f}")
            for key in ('SIZE-F002_equiv', 'SIZE-F002_uses_spur',
                        'SIZE-SHUF-SIZE_equiv'):
                dd = co['diffs'][key]
                hk = f'k{k}_{name}_{env}_{key}'
                print(f"   d {key}: {dd['d']:+.3f} CI[{dd['ci'][0]:+.3f},{dd['ci'][1]:+.3f}] "
                      f"p={dd['p']:.4g} holm={holm.get(hk, float('nan')):.4g}")
            print('   EQ|pool_equiv', co['eq_given_pool_equiv'])
