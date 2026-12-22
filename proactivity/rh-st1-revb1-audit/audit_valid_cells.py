"""Post-hoc sensitivity audit (proposal, not canon): RH-ST1 Rev B.1
theta recomputed over valid defined subcells only, from existing cache.
Invalid = XOR2_OLD (E*=0 >50% per locked rule). AND2_NEW undefined.
Same predictions/bootstrap scheme as locked code; only macro set changes.
"""
import sys, json
sys.path.insert(0, '/home/hatch/workspace/proactivity/rh-st1-revb1')
import numpy as np
import test_rh_st1_revb1 as M

rng = np.random.default_rng(2026128001)
out = {}
for k in (8, 16):
    pilot = M.collect('pilot', k, M.PILOT_REPS)
    refs = M.pilot_reference(pilot, k)
    thr, _ = M.calibrate_thresholds(pilot, refs, k)
    test = M.collect('test', k, M.TEST_REPS)
    for ramp in ('A', 'B'):
        sa = M.stratum_analysis(test, refs, thr, k, ramp, rng)
        valid = {s: r for s, r in sa['subcells'].items()
                 if r is not None and not s.startswith('XOR2_OLD')}
        theta = float(np.mean([r['delta'] for r in valid.values()]))
        boot = []
        test_reps = np.arange(100, 200)
        for _ in range(2000):
            chosen = rng.choice(test_reps, size=len(test_reps), replace=True)
            deltas, ok = [], True
            for r in valid.values():
                idx = np.concatenate([np.where(r['rep'] == c)[0]
                                      for c in chosen if (r['rep'] == c).any()])
                if len(set(r['y'][idx].tolist())) < 2:
                    ok = False; break
                deltas.append(M.C8.auc_score(r['y'][idx], r['p1'][idx])
                              - M.C8.auc_score(r['y'][idx], r['p0'][idx]))
            if ok:
                boot.append(float(np.mean(deltas)))
        boot = np.array(boot)
        out[f'k{k}_{ramp}'] = {
            'theta_reported_6cell': sa['theta'],
            'theta_valid4': theta,
            'ci_valid4': [float(np.percentile(boot, 2.5)),
                          float(np.percentile(boot, 97.5))],
            'p_boot_le_002': float(np.mean(boot <= 0.02)),
            'valid_subcells': {s: r['delta'] for s, r in valid.items()},
            'n_boot': int(len(boot)),
        }
        print(f"k{k}_{ramp}: reported {sa['theta']:+.6f}  valid4 {theta:+.6f} "
              f"CI[{out[f'k{k}_{ramp}']['ci_valid4'][0]:+.6f},"
              f"{out[f'k{k}_{ramp}']['ci_valid4'][1]:+.6f}] "
              f"p(<=0.02)={out[f'k{k}_{ramp}']['p_boot_le_002']:.3f}")
json.dump(out, open('/home/hatch/workspace/proactivity/rh-st1-revb1-audit/valid_cells_audit.json', 'w'), indent=2)
