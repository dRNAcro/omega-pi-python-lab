#!/usr/bin/env python3
"""K2-R Rev D stvarno izveden, prijedlog nije kanon, REF v0.9.7, AR215.
Manifest zakljucan prije izvedbe. Deterministicki jedan SWAP par."""
import json, os, sys, hashlib
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/implementation-gate-test')
import test_implementation_gate as IG

BASE = 2026159000
IG.BASE = BASE
FR = IG.FR
FR.BASE = BASE; FR.F2.BASE = BASE; FR.F2.C16.BASE = BASE
FR.F2.C16.C15.BASE = BASE; FR.F2.C16.C15.M.BASE = BASE
FR.F2.C16.C15.M.CT13.BASE = BASE
REPS = 100; B_BOOT = 10000; BOOT_SEED = 2026159999
HERE = os.path.dirname(os.path.abspath(__file__))


def f_bits(F):
    return np.ascontiguousarray(F, dtype=np.float64).view(np.uint64)


def extract_k2r(cell, perm=None, swap=False):
    """Kao IG.extract, ali SWAP = jedan deterministicki par:
    stanja sortirana po vmask, prvo stanje + prvo sljedece s
    bitovno razlicitim F profilom. Vraca i klasu A/B/C."""
    P, S, q = cell['P'], cell['S'], cell['q']
    sc = P['errA'] + 0.10 * P['cp']
    if perm is not None:
        inv = np.empty(len(perm), dtype=int); inv[perm] = np.arange(len(perm))
        q = inv[q]
        errA, cp, vms_all, cn = (P['errA'][perm], P['cp'][perm],
                                 P['vms'][perm], P['cn'][perm])
        sc = errA + 0.10 * cp
        Pp = dict(P); Pp.update(errA=errA, cp=cp, vms=vms_all, cn=cn,
                                masks=P['masks'][perm],
                                size=P['size'][perm], seq=P['seq'][perm])
    else:
        Pp, vms_all, cn = P, P['vms'], P['cn']
    states = {}
    for idx in q:
        vm = int(vms_all[idx]); key = (float(sc[idx]), vm)
        if vm not in states or key < states[vm][0]:
            states[vm] = (key, int(idx))
    ids = sorted(states)
    rep_idx = [states[vm][1] for vm in ids]
    F = FR.f_matrix(FR.node_masks64(S, cell['k'], cell['nc'], cn[rep_idx]))
    bits = f_bits(F)
    # klasifikacija prije intervencije, bitovna razlicitost
    pair = None
    if len(ids) < 2:
        klass = 'C'
    else:
        for j in range(1, len(ids)):
            if np.any(bits[j] != bits[0]):
                pair = (0, j); break
        klass = 'A' if pair is not None else 'B'
    swapped = False
    if swap and pair is not None:
        i, j = pair
        F = F.copy(); F[[i, j]] = F[[j, i]]; swapped = True
    Rt = []
    for probe in IG.PROBES:
        dist = np.abs(F - probe[None, :]).mean(axis=1) / 2.0
        order = sorted(range(len(ids)), key=lambda i: (dist[i], ids[i]))
        Rt.append(tuple(ids[i] for i in order[:IG.KR]))
    Et = []; leader = float(sc[q].min())
    for eps in IG.EPS_GRID:
        qe = np.where(sc <= leader + eps)[0]
        vals, veto = IG.F2.s1_vals(Pp, qe, cell['ytr'])
        p = IG.pick_canonical(vals, vms_all[qe], veto)
        Et.append(int(vms_all[qe[p]]))
    pick_vm = Et[2]
    At = F[ids.index(pick_vm)].copy()
    return dict(ids=tuple(ids), F=F, Rt=tuple(Rt), Et=tuple(Et), At=At,
                pick_vm=pick_vm, klass=klass, pair=pair, swapped=swapped,
                f_finite=bool(np.all(np.isfinite(F))))


def run_rep(args):
    k, rep = args; rows = []
    for truth in IG.TRUTHS:
        for env in IG.ENVS:
            cell = FR.make_cell(k, rep, truth, env, 'S'); cell['k'] = k
            O0 = extract_k2r(cell)
            O0b = extract_k2r(cell)
            rng = np.random.default_rng(BASE + rep * 7919 + k * 104729
                                        + IG.TRUTHS.index(truth) * 131
                                        + IG.ENVS.index(env))
            perm = rng.permutation(len(cell['P']['errA']))
            O1 = extract_k2r(cell, perm=perm)
            O2 = extract_k2r(cell, swap=True)
            Oneu = extract_k2r(cell)  # neutralni identican prolaz
            rows.append(dict(
                k=k, rep=rep, truth=truth, env=env, klass=O0['klass'],
                nstates=len(O0['ids']), swapped=bool(O2['swapped']),
                D_K0=IG.distances(O0, O0b), D_K1=IG.distances(O0, O1),
                D_SWAP=IG.distances(O0, O2), D_NEU=IG.distances(O0, Oneu),
                pick_changed=bool(O2['pick_vm'] != O0['pick_vm']),
                f_finite=bool(O0['f_finite'] and O2['f_finite'])))
    return rows


def main():
    jobs = [(k, r) for k in (8, 16) for r in range(REPS)]
    with Pool(4) as pool:
        out = pool.map(run_rep, jobs)
    rows = [r for sub in out for r in sub]
    n = len(rows)
    A = [r for r in rows if r['klass'] == 'A']
    covA = len(A) / n
    covS = float(np.mean([r['swapped'] for r in rows]))
    dr_swap_A = np.array([r['D_SWAP'][1] for r in A])
    dr_neu_A = np.array([r['D_NEU'][1] for r in A])
    med_swap = float(np.median(dr_swap_A)) if len(A) else float('nan')
    med_neu = float(np.median(dr_neu_A)) if len(A) else float('nan')
    delta = med_swap - med_neu
    # joint-rep bootstrap: jedinica rep (oba k, sve istine/okoline)
    by_rep = {}
    for r in A:
        by_rep.setdefault(r['rep'], []).append(r)
    rep_ids = sorted(by_rep)
    rng = np.random.default_rng(BOOT_SEED)
    deltas = []
    for _ in range(B_BOOT):
        draw = rng.choice(rep_ids, size=len(rep_ids), replace=True)
        sw, ne = [], []
        for rid in draw:
            for r in by_rep[rid]:
                sw.append(r['D_SWAP'][1]); ne.append(r['D_NEU'][1])
        deltas.append(np.median(sw) - np.median(ne))
    deltas = np.array(deltas)
    ci = [float(np.quantile(deltas, 0.025, method='linear')),
          float(np.quantile(deltas, 0.975, method='linear'))]
    maxK0 = max(max(r['D_K0']) for r in rows)
    maxK1 = max(max(r['D_K1']) for r in rows)
    maxNEU = max(max(r['D_NEU']) for r in rows)
    pick_changed_frac = float(np.mean([r['pick_changed'] for r in rows]))
    finite = all(r['f_finite'] and all(np.isfinite(v) and 0 <= v <= 1
                                       for v in r['D_SWAP'] + r['D_NEU'])
                 for r in rows)
    crit = dict(coverage_A=bool(covA >= 0.95),
                coverage_SWAP=bool(covS >= 0.95),
                median_DR_A=bool(np.isfinite(med_swap) and med_swap >= 0.10),
                lower_CI=bool(np.isfinite(ci[0]) and ci[0] > 0),
                K0K1_exact=bool(maxK0 == 0.0 and maxK1 == 0.0),
                pick_unchanged=bool(pick_changed_frac == 0.0),
                neutral_exact=bool(maxNEU == 0.0),
                finite_valid=bool(finite))
    verdict = ('MANIPULATION_VALIDATED' if all(crit.values())
               else 'K2-R FAIL')
    # stratumi
    strata = {}
    for keyfn, name in [(lambda r: f"k{r['k']}", 'k'),
                        (lambda r: r['env'], 'env'),
                        (lambda r: ('wall' if r['truth'] in FR.WALL
                                     else 'primary'), 'group'),
                        (lambda r: r['truth'], 'truth')]:
        d = {}
        for r in rows:
            d.setdefault(keyfn(r), []).append(r)
        strata[name] = {kk: dict(
            n=len(v), covA=float(np.mean([x['klass'] == 'A' for x in v])),
            covSWAP=float(np.mean([x['swapped'] for x in v])),
            median_DR_A=(float(np.median([x['D_SWAP'][1] for x in v
                                           if x['klass'] == 'A']))
                         if any(x['klass'] == 'A' for x in v) else None))
            for kk, v in sorted(d.items())}
    res = dict(n_cells=n, class_counts={c: int(sum(r['klass'] == c
                                                   for r in rows))
                                        for c in 'ABC'},
               coverage_A=covA, coverage_SWAP=covS,
               median_DR_SWAP_A=med_swap, median_DR_neutral_A=med_neu,
               DeltaDR=delta, DeltaDR_CI95=ci,
               DC_median_A=float(np.median([r['D_SWAP'][0] for r in A])),
               DE_median_A=float(np.median([r['D_SWAP'][2] for r in A])),
               DA_median_A=float(np.median([r['D_SWAP'][3] for r in A])),
               max_D_K0=maxK0, max_D_K1=maxK1, max_D_neutral=maxNEU,
               pick_changed_frac=pick_changed_frac,
               criteria=crit, verdict=verdict, strata=strata,
               manifest_sha256=hashlib.sha256(open(os.path.join(
                   HERE, 'manifest_zakljucan.json'), 'rb').read()).hexdigest())
    json.dump(res, open(os.path.join(HERE, 'rezultati_k2r_revd.json'), 'w'),
              indent=1)
    lines = [f"n_cells={n} classes={res['class_counts']}",
             f"coverage_A={covA:.4f} coverage_SWAP={covS:.4f}",
             f"median_DR_SWAP_A={med_swap:.4f} median_DR_neutral_A={med_neu:.4f}",
             f"DeltaDR={delta:.4f} CI95[{ci[0]:.4f},{ci[1]:.4f}]",
             f"DC/DE/DA median A={res['DC_median_A']:.4f}/"
             f"{res['DE_median_A']:.4f}/{res['DA_median_A']:.4f}",
             f"maxD K0={maxK0} K1={maxK1} neutral={maxNEU} "
             f"pick_changed_frac={pick_changed_frac}",
             f"criteria={crit}", f"verdict={verdict}",
             f"manifest_sha256={res['manifest_sha256']}"]
    for nm, d in strata.items():
        for kk, v in d.items():
            lines.append(f"stratum {nm}={kk} n={v['n']} covA={v['covA']:.3f} "
                         f"covSWAP={v['covSWAP']:.3f} "
                         f"median_DR_A={v['median_DR_A']}")
    txt = '\n'.join(lines)
    open(os.path.join(HERE, 'rezultati_k2r_revd.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
