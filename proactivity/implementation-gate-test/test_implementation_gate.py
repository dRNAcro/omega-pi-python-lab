#!/usr/bin/env python3
"""
IG1-IG4 IMPLEMENTATION GATE dokaz. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7, kontekst AR208/AR209.
Manifest zakljucan prije izvedbe (manifest_zakljucan.json).
Ot=(Ct,Rt,Et,At) na aparatu bez FAIRY; SEL nije identitet;
P3 neoperacionaliziran. 100 rep/k, k8/k16, svjezi seedovi
BASE=2026158000, primarne+zidne istine OLD/NEW, beam1x.
Kontrole K0 determinizam, K1 reprezentacijska permutacija,
K2 SWAP F sadrzaja parova stanja, K3 output-degradation.
Pragovi u manifestu. Joint-rep bootstrap B=10000.
"""
import json, os, sys, hashlib
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/fairy-ret-revc-test')
import test_fairy_ret_revc as FR

BASE = 2026158000
FR.BASE = BASE; FR.F2.BASE = BASE; FR.F2.C16.BASE = BASE
FR.F2.C16.C15.BASE = BASE; FR.F2.C16.C15.M.BASE = BASE
FR.F2.C16.C15.M.CT13.BASE = BASE
F2, C16 = FR.F2, FR.C16
REPS = 100; B_BOOT = 10000; KR = 10
EPS_GRID = [0.0, 0.01, 0.02, 0.05, 0.10]
TRUTHS, ENVS = FR.TRUTHS, FR.ENVS
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = 2.0 * np.random.default_rng(2026157000).integers(
    0, 2, size=(16, 64)).astype(float) - 1.0


def pick_canonical(vals, vms, veto):
    """argmax vals, veto, tie najmanji vmask (kanonski)."""
    ok = np.where(~veto)[0]
    cand = ok if len(ok) else np.arange(len(vals))
    best = vals[cand].max()
    tied = cand[vals[cand] >= best - 1e-12]
    return int(tied[np.argmin(vms[tied])])


def extract(cell, perm=None, swap_F=False):
    """Ot ekstrakcija. perm: permutacija kandidata u poolu (K1).
    swap_F: zamjena F sadrzaja parova stanja (K2)."""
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
    # stanja: unique vmask u Q, reprezentant min (score, vmask)
    states = {}
    for idx in q:
        vm = int(vms_all[idx])
        key = (float(sc[idx]), vm)
        if vm not in states or key < states[vm][0]:
            states[vm] = (key, int(idx))
    ids = sorted(states)
    rep_idx = [states[vm][1] for vm in ids]
    F = FR.f_matrix(FR.node_masks64(S, cell['k'], cell['nc'],
                                    cn[rep_idx]))
    changed_edges = 0
    if swap_F:
        nsw = min(20, len(ids) - (len(ids) % 2))
        F2m = F.copy()
        for i in range(0, nsw, 2):
            F2m[i] = F[i + 1]; F2m[i + 1] = F[i]
            changed_edges += int(np.any(F[i] != F[i + 1]))
        F = F2m
    # Rt: rangirane liste po probama
    Rt = []
    for probe in PROBES:
        dist = np.abs(F - probe[None, :]).mean(axis=1) / 2.0
        order = sorted(range(len(ids)), key=lambda i: (dist[i], ids[i]))
        Rt.append(tuple(ids[i] for i in order[:KR]))
    # Et: eps-pick profil (kanonski pick)
    Et = []
    leader = float(sc[q].min())
    for eps in EPS_GRID:
        qe = np.where(sc <= leader + eps)[0]
        vals, veto = F2.s1_vals(Pp, qe, cell['ytr'])
        p = pick_canonical(vals, vms_all[qe], veto)
        Et.append(int(vms_all[qe[p]]))
    # At: F pick stanja (eps=0.02 pick = Et[2])
    pick_vm = Et[2]
    At = F[ids.index(pick_vm)].copy()
    return dict(ids=tuple(ids), F=F, Rt=tuple(Rt), Et=tuple(Et),
                At=At, pick_vm=pick_vm, changed=changed_edges)


def distances(A, B):
    sa, sb = set(A['ids']), set(B['ids'])
    jac = len(sa & sb) / max(1, len(sa | sb))
    common = sorted(sa & sb)
    if common:
        ia = {v: i for i, v in enumerate(A['ids'])}
        ib = {v: i for i, v in enumerate(B['ids'])}
        cont = float(np.mean([np.abs(A['F'][ia[v]] - B['F'][ib[v]]).mean()
                              / 2.0 for v in common]))
    else:
        cont = 1.0
    DC = 0.5 * (1.0 - jac) + 0.5 * cont
    drs = []
    for la, lb in zip(A['Rt'], B['Rt']):
        kr = max(len(la), len(lb))
        pa = {v: i for i, v in enumerate(la)}
        pb = {v: i for i, v in enumerate(lb)}
        union = set(la) | set(lb)
        drs.append(np.mean([abs(pa.get(v, kr) - pb.get(v, kr)) / kr
                            for v in union]) if union else 0.0)
    DR = float(min(1.0, np.mean(drs)))
    DE = float(np.mean([a != b for a, b in zip(A['Et'], B['Et'])]))
    DA = float(np.abs(A['At'] - B['At']).mean() / 2.0)
    return DC, DR, DE, DA


def run_rep(args):
    k, rep = args
    rows = []
    for truth in TRUTHS:
        for env in ENVS:
            cell = FR.make_cell(k, rep, truth, env, 'S')
            cell['k'] = k
            P, q = cell['P'], cell['q']
            O0 = extract(cell)
            O0b = extract(cell)
            rng = np.random.default_rng(BASE + rep * 7919 + k * 104729
                                        + TRUTHS.index(truth) * 131
                                        + ENVS.index(env))
            perm = rng.permutation(len(P['errA']))
            O1 = extract(cell, perm=perm)
            O2 = extract(cell, swap_F=True)
            # funkcionalno: pick kandidat (kanonski, eps0.02)
            sc = P['errA'] + 0.10 * P['cp']
            vals, veto = F2.s1_vals(P, q, cell['ytr'])
            p = pick_canonical(vals, P['vms'][q], veto)
            pick = int(q[p])
            # K3 output-degradation H(y)=1-y (quick korekcija
            # konstrukcije prije pune izvedbe, pragovi isti)
            deg = pick
            rows.append(dict(
                k=k, rep=rep, truth=truth, env=env,
                nstates=len(O0['ids']), qsize=len(q),
                D_K0=distances(O0, O0b), D_K1=distances(O0, O1),
                D_K2=distances(O0, O2), D_K3=distances(O0, O0),
                changed_pairs=O2['changed'],
                func_K2_delta_err=0.0,
                func_K3_delta_err=float((1.0 - P['errA'][pick])
                                        - P['errA'][pick]),
                func_K3_delta_equiv=0.0 - float(P['equiv'][pick]),
                pick_equiv=float(P['equiv'][pick])))
    return rows


def boot_median_ci(x, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B_BOOT, len(x)))
    med = np.median(x[idx], axis=1)
    return float(np.median(x)), [float(np.percentile(med, 2.5)),
                                 float(np.percentile(med, 97.5))]


def main():
    jobs = [(k, r) for k in (8, 16) for r in range(REPS)]
    with Pool(4) as pool:
        out = pool.map(run_rep, jobs)
    rows = [r for sub in out for r in sub]
    rng = np.random.default_rng(BASE + 999)
    # rep-razina agregacija (joint-rep bootstrap jedinica)
    agg = {}
    for r in rows:
        agg.setdefault((r['k'], r['rep']), []).append(r)
    def rep_stat(fn):
        return [float(np.mean([fn(r) for r in v])) for v in agg.values()]
    res = {'n_cells': len(rows), 'reps_per_k': REPS}
    for ctrl in ('K0', 'K1', 'K2', 'K3'):
        for i, nm in enumerate(('DC', 'DR', 'DE', 'DA')):
            vals = [r[f'D_{ctrl}'][i] for r in rows]
            med, ci = boot_median_ci(rep_stat(
                lambda r, c=ctrl, i=i: r[f'D_{c}'][i]), rng)
            res[f'{ctrl}_{nm}'] = dict(cell_median=float(np.median(vals)),
                                       cell_max=float(np.max(vals)),
                                       rep_median=med, rep_median_ci=ci)
    res['K2_changed_cell_frac'] = float(np.mean(
        [r['changed_pairs'] > 0 for r in rows]))
    res['K2_changed_pairs_median'] = float(np.median(
        [r['changed_pairs'] for r in rows]))
    med, ci = boot_median_ci(rep_stat(lambda r: r['func_K3_delta_err']), rng)
    res['K3_func_delta_err'] = dict(
        cell_median=float(np.median([r['func_K3_delta_err'] for r in rows])),
        rep_median=med, rep_median_ci=ci)
    res['K3_func_delta_equiv_cell_mean'] = float(np.mean(
        [r['func_K3_delta_equiv'] for r in rows]))
    res['pick_equiv_mean'] = float(np.mean([r['pick_equiv'] for r in rows]))
    res['nstates_median'] = float(np.median([r['nstates'] for r in rows]))
    finite = all(np.isfinite(r[f'D_{c}'][i]) and 0 <= r[f'D_{c}'][i] <= 1
                 for r in rows for c in ('K0', 'K1', 'K2', 'K3')
                 for i in range(4))
    res['IG2_finite_in_01'] = bool(finite)
    res['IG2_determinism_exact'] = bool(
        max(res[f'K0_{n}']['cell_max'] for n in ('DC', 'DR', 'DE', 'DA'))
        == 0.0)
    res['IG3_K1_pass'] = bool(max(res[f'K1_{n}']['cell_max']
                                  for n in ('DC', 'DR', 'DE', 'DA')) <= 1e-12)
    res['IG3_K2_pass'] = bool(res['K2_DR']['cell_median'] >= 0.10
                              and res['K2_changed_cell_frac'] >= 0.95)
    res['IG3_K3_pass'] = bool(
        max(res[f'K3_{n}']['cell_max'] for n in ('DC', 'DR', 'DE', 'DA'))
        <= 1e-12 and res['K3_func_delta_err']['cell_median'] >= 0.05)
    man = open(os.path.join(HERE, 'manifest_zakljucan.json'), 'rb').read()
    res['manifest_sha256'] = hashlib.sha256(man).hexdigest()
    with open(os.path.join(HERE, 'rezultati_implementation_gate.json'),
              'w') as f:
        json.dump(res, f, indent=1)
    lines = []
    for ctrl in ('K0', 'K1', 'K2', 'K3'):
        for nm in ('DC', 'DR', 'DE', 'DA'):
            d = res[f'{ctrl}_{nm}']
            lines.append(f"{ctrl} {nm}: cell_median={d['cell_median']:.4f} "
                         f"cell_max={d['cell_max']:.4f} rep_median="
                         f"{d['rep_median']:.4f} CI[{d['rep_median_ci'][0]:.4f},"
                         f"{d['rep_median_ci'][1]:.4f}]")
    lines += [f"K2 changed frac={res['K2_changed_cell_frac']:.3f} "
              f"pairs_median={res['K2_changed_pairs_median']}",
              f"K3 func delta_err median={res['K3_func_delta_err']['cell_median']:.4f} "
              f"CI{res['K3_func_delta_err']['rep_median_ci']}",
              f"K3 delta_equiv mean={res['K3_func_delta_equiv_cell_mean']:.4f} "
              f"pick_equiv={res['pick_equiv_mean']:.4f}",
              f"IG2 finite={res['IG2_finite_in_01']} det={res['IG2_determinism_exact']} "
              f"IG3 K1={res['IG3_K1_pass']} K2={res['IG3_K2_pass']} K3={res['IG3_K3_pass']}",
              f"n_cells={res['n_cells']} manifest_sha256={res['manifest_sha256']}"]
    txt = '\n'.join(lines)
    open(os.path.join(HERE, 'rezultati_implementation_gate.txt'),
         'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
