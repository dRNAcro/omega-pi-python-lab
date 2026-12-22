#!/usr/bin/env python3
"""Post-hoc dijagnostika valjanosti I/RC iz cachea identiteta.
Nije preregistrirani kriterij: provjerava je li maska-relacija
semanticki identitet (RC_expr, ref vodja u kvorumu izraza,
coverage, delta_ref<=eps) ili artefakt iste train maske
predstavljene neekvivalentnim izrazom."""
import json, statistics
GRID = [50, 60, 65, 67.5, 70, 72.5, 75, 77.5, 80, 82.5, 85]
def name(a):
    return f"W{int(a) if float(a).is_integer() else a}C4"
for k in (8, 16):
    reps = json.load(open(
        f'/home/hatch/workspace/proactivity/a5-identity-rc/'
        f'cache_identity_k{k}.json'))
    print(f'k={k} |Qref|=1 u '
          f"{sum(len(r['W50C4']['qmask']) == 1 for r in reps)}/200, "
          f"ref ekviv {sum(r['W50C4']['equiv'] for r in reps)}/200")
    print(f"  {'W':>5s} {'RCmask':>7s} {'RCexpr':>7s} {'refInQ':>7s} "
          f"{'cov':>5s} {'leadMask':>8s} {'dRefMed':>8s} {'d<=eps':>7s}")
    for a in GRID:
        rows = [r[name(a)] for r in reps]
        rc_expr = statistics.mean(
            len(set(r[name(a)]['qexpr']) & set(r['W50C4']['qexpr']))
            / len(set(r['W50C4']['qexpr'])) for r in reps)
        ref_in = statistics.mean(
            r['W50C4']['leader'] in set(r[name(a)]['qexpr'])
            for r in reps)
        print(f"  {a:5g} {statistics.mean(x['RC'] for x in rows):7.3f} "
              f"{rc_expr:7.3f} {ref_in:7.3f} "
              f"{sum(x['coverage'] for x in rows):5d} "
              f"{statistics.mean(x['leader_mask_same'] for x in rows):8.3f} "
              f"{statistics.median(x['delta_ref'] for x in rows):8.4f} "
              f"{statistics.mean(x['delta_ref'] <= 0.02 for x in rows):7.3f}")
