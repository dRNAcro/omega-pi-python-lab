#!/usr/bin/env python3
"""
DOBRA VILA sim test. STVARNO IZVEDENO, JEDNOKRATNI SIM TEST,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7. Ideja Danijela
2026-12-17: vanjski neovisni izvor privremeno nadopunjava
kolapse probne jezgre; sto se dogada kad se vila ukloni?

DIZAJN ZAKLJUCAN PRIJE PUNE IZVEDBE (quick 3 rep/k samo za
kalibraciju detektora kolapsa, kriteriji nepromijenjeni):
Probna jezgra FULL aparat: standardna beam pretraga, pool
top-beam minsz reps, CP score errA+0.10*cp, Q eps0.02,
S1 proxy RA. 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi
upareni seedovi BASE=2026153000, primarne AND2/XOR2/ANDOR4/
ORAND4 + zidne AND3/AND4/MAJ3/ANDOR3, OLD/NEW, beam1x/2x.
KOLAPS (interni signal jezgre, bez EQ/clean oznaka):
|Q_CP| >= 20 (nesigurnost selekcije; quick: okida ~65%
celija, pokriva ~75% SEL neuspjeha).
DOBRA VILA: vanjski izvor s BUDZETOM 40 cistih (real-world)
oznaka po intervenciji, na slucajnom podskupu train primjera
(deterministicki seed celije); NADOPUNJUJE jezgru: filtrira CIJELI pool (izvan jezgrinog
kvoruma) na err_fairy <= min+0.025 pa S1 bira unutar
filtriranog skupa (quick: vila kao zamjena selektora steti
V2 -0.055, vila unutar Q tocno 0; ispravljeno PRIJE pune
izvedbe, kriteriji nepromijenjeni). V4 oracle pool-bound. Bez EQ; ciste oznake su vanjska
informacija koju jezgra nema i svaka intervencija se broji.
V0 bez vile. V1 vila samo na kolapsu. V2 vila uvijek.
V3 placebo: isti okidac, oznake permutirane. V4 oracle:
isti okidac, equiv pick u Q ako postoji (DIJAGNOSTICKA
GORNJA GRANICA, NEOSTVARIVA, jedina uporaba EQ).
UKLANJANJE/KATALIZATOR (beam1, slijed 8 istina fiksnim redom,
po okolini): faza A istine 1-4 vila V1, jezgra sprema prototip
vmask vilina picka pri intervenciji; faza B istine 5-8 vila
UKLONJENA, pick argmin(CPscore-0.02*Jaccard(vmask,prototip))
u Q. SEQ_V0 bez vile/prototipa, SEQ_V3 placebo vila faza A.
Katalizator: faza B SEL V1 > V0. Ovisnost: faza A dobitak
nestaje u fazi B (V1_B ~= V0_B). Placebo jednak: nespecificno.
Metrike SEL, G/A, LG/LA/LS, kolaps ucestalost, intervencije
po celiji, SEL po intervenciji (DeltaSEL/intervencije),
oporavak faza B. Primarno DeltaSEL V1-V0 makro, Holm
obitelj 4: V1-V0, V2-V0, V3-V0, V1-V3. Joint-rep bootstrap
B=10000. Bez sekvencijalnog povecanja.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct16-revb-pilot')
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct15c-pilot')
import test_ct16_revb_pilot as C16
BASE = 2026153000
C16.BASE = BASE; C16.C15.BASE = BASE
C16.C15.M.BASE = BASE; C16.C15.M.CT13.BASE = BASE
CT10, CT11, CT13, C15 = C16.CT10, C16.CT11, C16.CT13, C16.C15
REPS = 200; B_BOOT = 10000; Q_COLLAPSE = 20; FAIRY_N = 40
PRIMARY, WALL, TRUTHS, ENVS, BEAMS = (C16.PRIMARY, C16.WALL,
                                      C16.TRUTHS, C16.ENVS, C16.BEAMS)
HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ['V0', 'V1', 'V2', 'V3', 'V4']


def pop32(a):
    return C16.pop32(a)


def fairy_err(P, q, clean_y, idx):
    """Candidate pred bits at train idx vs clean labels."""
    masks = P['masks'][q]                      # (nq,3) uint64
    words = masks[:, idx // 64]                # (nq,40)
    bits = ((words >> (idx % 64).astype(np.uint64)) & 1).astype(int)
    return np.abs(bits - clean_y[idx][None, :]).mean(axis=1)


def fairy_pick(P, q, clean_y, idx, ytr, placebo=False, rng=None):
    cy = clean_y.copy()
    if placebo:
        cy = cy[rng.permutation(len(cy))]
    pool = np.arange(len(P['errA']))
    fe = fairy_err(P, pool, cy, idx)
    keep = pool[fe <= fe.min() + 0.025]
    return C15.select_s1(keep, P['errA'], P['size'], P['seq'],
                         P['masks'], ytr)


def eval_cell(k, rep, truth, env, bm, P, ytr, clean_y):
    errA, size, seq, cp = P['errA'], P['size'], P['seq'], P['cp']
    sc = errA + 0.10 * cp
    q = C16.q_of(sc, seq)
    pick0 = C15.select_s1(q, errA, size, seq, P['masks'], ytr)
    collapse = float(len(q) >= Q_COLLAPSE)
    rng = np.random.default_rng(
        BASE + rep * 100003 + k * 1009 + bm * 101 +
        TRUTHS.index(truth) * 17 + ENVS.index(env))
    idx = np.sort(rng.choice(len(clean_y), FAIRY_N, replace=False))
    pick_f = fairy_pick(P, q, clean_y, idx, ytr)
    pick_p = fairy_pick(P, q, clean_y, idx, ytr, placebo=True, rng=rng)
    eq_pool = np.where(P['equiv'])[0]
    pick_o = int(eq_pool[0]) if len(eq_pool) else pick0
    picks = {'V0': pick0,
             'V1': pick_f if collapse else pick0,
             'V2': pick_f,
             'V3': pick_p if collapse else pick0,
             'V4': pick_o if collapse else pick0}
    interv = {'V0': 0.0, 'V1': collapse, 'V2': 1.0,
              'V3': collapse, 'V4': collapse}
    out = {'collapse': collapse, 'Qsize': float(len(q))}
    G, A, _ = C16.metrics(P, pick0, q)
    out['G'] = G; out['A'] = A
    for v in ARMS:
        out[v + '_SEL'] = float(P['equiv'][picks[v]])
        out[v + '_interv'] = interv[v]
    return out, dict(P=P, q=q, sc=sc, pick0=pick0, collapse=collapse,
                     idx=idx, clean_y=clean_y, pick_f=pick_f,
                     pick_p=pick_p)


def seq_pick(st, prototype):
    P, q, sc = st['P'], st['q'], st['sc']
    if prototype == 0:
        bonus = np.zeros(len(q))
    else:
        inter = pop32(P['vms'][q] & np.uint32(prototype)).astype(float)
        union = pop32(P['vms'][q] | np.uint32(prototype)).astype(float)
        bonus = 0.02 * np.where(union > 0,
                                inter / np.maximum(union, 1), 0)
    vals = sc[q] - bonus
    return int(q[np.lexsort((P['seq'][q], vals))[0]])


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 3, 4)}
    cells = {e: {} for e in ENVS}
    store = {}
    for env in ENVS:
        for truth in TRUTHS:
            nc = CT10.TRUTHS[truth][0]
            d, envB, Xtr, ytr, evals, decoy = CT10.dataset(
                k, truth, env, draws[nc])
            acorr = CT11.acorr_of(d, nc + k)
            TT = np.array(CT10.TT[truth])
            cidx = sum(Xtr[:, v].astype(int) << v for v in range(nc))
            clean_y = TT[cidx].astype(int)
            cell = {}
            for bm in BEAMS:
                beam = CT13.BEAMS[k] * bm
                S = C15.search_mode(d, nc + k, beam, acorr, 0,
                                    expanded=False, nc=nc)
                P = C16.pool_arrays(k, truth, d, acorr, beam, S)
                out, st = eval_cell(k, rep, truth, env, bm, P, ytr,
                                    clean_y)
                for f, val in out.items():
                    cell[f'b{bm}_{f}'] = val
                if bm == 1:
                    store[(env, truth)] = st
            cells[env][truth] = cell
    # uklanjanje vile: slijed istina, faza A 1-4, faza B 5-8
    for env in ENVS:
        for arm in ('SEQ_V0', 'SEQ_V1', 'SEQ_V3'):
            prototype = np.uint32(0)
            for ti, truth in enumerate(TRUTHS):
                st = store[(env, truth)]; P = st['P']
                phase = 'A' if ti < 4 else 'B'
                interv = 0.0
                if phase == 'A' and arm != 'SEQ_V0' and st['collapse']:
                    pick = st['pick_f'] if arm == 'SEQ_V1' \
                        else st['pick_p']
                    prototype = np.uint32(P['vms'][pick])
                    interv = 1.0
                else:
                    pick = seq_pick(st, prototype)
                pre = f'seq_{arm}_{phase}_'
                cells[env][truth][pre + 'SEL'] = float(P['equiv'][pick])
                cells[env][truth][pre + 'interv'] = interv
    return {'k': k, 'rep': rep, 'cells': cells}


def holm(pvals):
    return C16.holm(pvals)


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    B = 500 if quick else B_BOOT
    print('Dobra vila sim test stvarno prijedlog nije kanon' +
          (' [QUICK]' if quick else ''), flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache)); print(f'k={k} cache {len(reps)}')
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '2')),
                      maxtasksperchild=5) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(run_rep,
                                      [(k, r) for r in todo[s:s + step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(reps, open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps_by_k[k] = [r for r in reps if r['rep'] < reps_n]
    # determinizam: rep0 k8 ponovno
    det = run_rep((8, 0))
    det_ok = det['cells'] == reps_by_k[8][0]['cells']
    print('determinism', det_ok, flush=True)
    keys = [(k, e, t) for k in (8, 16) for e in ENVS for t in TRUTHS]
    fields = sorted({f for t in TRUTHS
                     for f in reps_by_k[8][0]['cells']['OLD'][t]})
    F = {f: np.array([[r['cells'][e][t].get(f, np.nan)
                       for r in reps_by_k[k]]
                      for (k, e, t) in keys], float) for f in fields}
    rng = np.random.default_rng(BASE + 888000)
    counts = {}
    for k in (8, 16):
        idx = rng.integers(0, reps_n, size=(B, reps_n))
        c = np.zeros((B, reps_n))
        for b in range(B):
            c[b] = np.bincount(idx[b], minlength=reps_n)
        counts[k] = c / reps_n
    k_of = np.array([x[0] for x in keys])
    boot = {}
    for f in fields:
        bm_ = np.empty((len(keys), B))
        for k in (8, 16):
            rows = np.where(k_of == k)[0]
            bm_[rows] = F[f][rows] @ counts[k].T
        boot[f] = bm_

    def macro(field_list, rows):
        est = np.mean([F[f][rows].mean() for f in field_list])
        boots = np.mean([boot[f][rows].mean(axis=0)
                         for f in field_list], axis=0)
        return float(est), boots

    def ci(boots):
        return [float(np.percentile(boots, 2.5)),
                float(np.percentile(boots, 97.5))]

    def contrast(f1_list, f0_list, rows):
        ests, bl = [], []
        for f1, f0 in zip(f1_list, f0_list):
            ests.append((F[f1][rows] - F[f0][rows]).mean())
            bl.append((boot[f1][rows] - boot[f0][rows]).mean(axis=0))
        boots = np.mean(bl, 0)
        p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        return {'delta': float(np.mean(ests)), 'ci95': ci(boots),
                'p_diff': float(max(p, 1.0 / B))}

    allrows = list(range(len(keys)))
    res = {'design': {'reps_per_k': reps_n, 'base': BASE,
                      'B_boot': B, 'q_collapse': Q_COLLAPSE,
                      'fairy_labels_per_intervention': FAIRY_N,
                      'determinism': bool(det_ok)}}
    table = {}
    for bm in BEAMS:
        for v in ARMS:
            sel, _ = macro([f'b{bm}_{v}_SEL'], allrows)
            inter, _ = macro([f'b{bm}_{v}_interv'], allrows)
            table[f'b{bm}_{v}'] = {'SEL': sel, 'interv_rate': inter}
        g, _ = macro([f'b{bm}_G'], allrows)
        a, _ = macro([f'b{bm}_A'], allrows)
        col, _ = macro([f'b{bm}_collapse'], allrows)
        qs, _ = macro([f'b{bm}_Qsize'], allrows)
        table[f'b{bm}_core'] = {'G': g, 'A': a, 'collapse_rate': col,
                                'Qsize_mean': qs,
                                'LG': 1 - g, 'LA': g - a}
        print(f"b{bm} G={g:.4f} A={a:.4f} collapse={col:.4f} " +
              ' '.join(f"{v}={table[f'b{bm}_{v}']['SEL']:.4f}"
                       f"(i{table[f'b{bm}_{v}']['interv_rate']:.3f})"
                       for v in ARMS), flush=True)
    res['table'] = table
    # primarna obitelj makro preko beamova
    fam = [('V1', 'V0'), ('V2', 'V0'), ('V3', 'V0'), ('V1', 'V3')]
    contrasts = {}
    for a, b in fam:
        contrasts[f'{a}-{b}'] = contrast(
            [f'b{bm}_{a}_SEL' for bm in BEAMS],
            [f'b{bm}_{b}_SEL' for bm in BEAMS], allrows)
    adj = holm(np.array([contrasts[f'{a}-{b}']['p_diff']
                         for a, b in fam]))
    for (a, b), p in zip(fam, adj):
        contrasts[f'{a}-{b}']['holm_p'] = float(p)
        c = contrasts[f'{a}-{b}']
        print(f"{a}-{b} dSEL={c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] "
              f"Holm={p:.4f}", flush=True)
    res['contrasts'] = contrasts
    # SEL po intervenciji V1
    d = contrasts['V1-V0']['delta']
    irate = np.mean([table[f'b{bm}_V1']['interv_rate'] for bm in BEAMS])
    res['sel_per_intervention_V1'] = float(d / irate) if irate else None
    # robustnost V1-V0
    robust = {}
    for gname, rows in (
            ('OLD', [i for i, x in enumerate(keys) if x[1] == 'OLD']),
            ('NEW', [i for i, x in enumerate(keys) if x[1] == 'NEW']),
            ('primary', [i for i, x in enumerate(keys)
                         if x[2] in PRIMARY]),
            ('wall', [i for i, x in enumerate(keys) if x[2] in WALL]),
            ('k8', [i for i, x in enumerate(keys) if x[0] == 8]),
            ('k16', [i for i, x in enumerate(keys) if x[0] == 16])):
        robust[gname] = contrast(
            [f'b{bm}_V1_SEL' for bm in BEAMS],
            [f'b{bm}_V0_SEL' for bm in BEAMS], rows)
        c = robust[gname]
        print(f"V1-V0 {gname} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]",
              flush=True)
    res['robustness_V1_V0'] = robust
    # slijed uklanjanja: faza A istine 1-4, B 5-8 (beam1)
    seq = {}
    for arm in ('SEQ_V0', 'SEQ_V1', 'SEQ_V3'):
        for phase, truths in (('A', TRUTHS[:4]), ('B', TRUTHS[4:])):
            rows = [i for i, x in enumerate(keys) if x[2] in truths]
            est, boots = macro([f'seq_{arm}_{phase}_SEL'], rows)
            seq[f'{arm}_{phase}'] = {'SEL': est, 'ci95': ci(boots)}
    for a, b, phase, truths in (
            ('SEQ_V1', 'SEQ_V0', 'A', TRUTHS[:4]),
            ('SEQ_V1', 'SEQ_V0', 'B', TRUTHS[4:]),
            ('SEQ_V3', 'SEQ_V0', 'B', TRUTHS[4:]),
            ('SEQ_V1', 'SEQ_V3', 'B', TRUTHS[4:])):
        rows = [i for i, x in enumerate(keys) if x[2] in truths]
        seq[f'{a}-{b}_{phase}'] = contrast(
            [f'seq_{a}_{phase}_SEL'], [f'seq_{b}_{phase}_SEL'], rows)
        c = seq[f'{a}-{b}_{phase}']
        print(f"{a}-{b} faza{phase} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]",
              flush=True)
    print('SEQ SEL', {k2: round(v['SEL'], 4) for k2, v in seq.items()
                      if 'SEL' in v}, flush=True)
    res['sequence'] = seq
    # presuda
    v1 = contrasts['V1-V0']; v3 = contrasts['V3-V0']
    b_gain = seq['SEQ_V1-SEQ_V0_B']
    if v1['ci95'][0] <= 0:
        verdict = 'NO_FAIRY_EFFECT'
    elif v3['ci95'][0] > 0 and contrasts['V1-V3']['ci95'][0] <= 0:
        verdict = 'PLACEBO_NOT_SPECIFIC'
    elif b_gain['ci95'][0] > 0:
        verdict = 'CATALYST'
    else:
        verdict = 'DEPENDENCE_ON_EXTERNAL_SOURCE'
    res['verdict'] = verdict
    print('PRESUDA', verdict, flush=True)
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_dobra_vila.json', 'w'),
                  indent=1)
    return res


if __name__ == '__main__':
    main()
