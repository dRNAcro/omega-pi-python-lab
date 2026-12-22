#!/usr/bin/env python3
"""
Potraga za REL_X alternativom (O1/O3/O8) - STVARNO,
PRIJEDLOG, nije kanon. 2026-12-16. Copilot AR130/AR132:
najjaci falsifikator = sustav BEZ REL_B koji reproducira
S0. Prethodni skup (errA sam, VAR sam, permutacije) pao je
daleko. Ovdje jaci REL_X kandidati koji uopce ne koriste
drugu okolinu (errB se racuna samo za S0 referencu):
  X1_SPARSE2: argmin errA uz nvar<=2
  X2_SPARSE3: argmin errA uz nvar<=3
  X3_MDL02:   errA + 0.02*size
  X4_MDL04:   errA + 0.04*size
  X5_NVAR03:  errA + 0.03*nvar
  X6_COLLIDER: par varijabli s max (uvjetna ovisnost
    - marginalna ovisnost) iz train raspodjele
    (collider potpis roditelja), argmin errA medju
    kandidatima cije su varijable podskup para
  X7_CORRPEN: errA + 0.10*srednji |corr(var,y)| izraza
  X8_FOLDVOTE: 5-fold glasovanje argmin(errA_bez_folda
    + 0.008*size)
  X9_BOOTVOTE: 25 poduzoraka 80/160, glasovanje
    argmin(errA_pod + 0.008*size)
  X10_SPARSE2_C6: X1 score, C6 min-nvar reprezentanti
  X11_COLLIDER_C6: X6 score, C6 reprezentanti
Svi REL_X scoreovi ovise samo o train podacima, pa je
vodja isti za svaki W; usporedba sa S0 na W67.5
(primarno) i W75 (sekundarno).
Aparat/CRN isti LI-3..LI-14 + falsifikacija: 200
ponavljanja po k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4.
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 0.872/172/141 i 0.656/129/60,
  W75 0.488/92/38 i 0.156/26/1; K0 0.159/0.053;
  S0 W67.5 0.846/167 i 0.651/128, W75 0.396/72 i
  0.116/18; A1 errA W67.5 0.165/24 i 0.037/0.
  REPRODUCIRA (falsifikacija REL_B nuznosti u ovom
  aparatu): CF >= CF(S0)-0.02 I ekviv >= ekviv(S0)
  -0.05 na OBA k (W67.5).
  FALSIFICIRANO ako ijedan REL_X reproducira; inace
  REL_X nije pronadjen ovim skupom (ne dokaz
  jedinstvenosti).
Ograde unaprijed: X1/X2/X5/X6/X10/X11 nose dizajnerov
prior rijetkosti/para (istina: 2 uzrocne varijable);
X3/X4/X7/X8/X9 nemaju eksplicitan prior "2". Beam/
generator nose train kontekst. Ista data/CRN, jedna os
CORR=4, beam raste s k. Profil LI-6/7/13/ST-1 ne
testira se cijeli; reprodukcija S0 na W67.5/W75 je
prvi prag.
"""
import json, os, random, sys
from collections import Counter
import numpy as np
from multiprocessing import Pool
for _p in ('a5-li7-sufficiency', 'a5-li6-minimal',
           'a5-identity-rc', 'a5-ablation-w675-w85',
           'a5-coverage-scaling', 'a5-adversarial',
           'a5-q-gate'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_li7_sufficiency as L7
import test_a5_li6_minimal as L6
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = [67.5, 75]
ALTS = ['X1_SPARSE2', 'X2_SPARSE3', 'X3_MDL02',
        'X4_MDL04', 'X5_NVAR03', 'X6_COLLIDER',
        'X7_CORRPEN', 'X8_FOLDVOTE', 'X9_BOOTVOTE',
        'X10_SPARSE2_C6', 'X11_COLLIDER_C6']
REPL = {8: {'gen': 196, 'k0': 0.159,
            'FULL': {67.5: (0.872, 172, 141),
                     75: (0.488, 92, 38)},
            'S0': {67.5: (0.846, 167), 75: (0.396, 72)},
            'A1': (0.165, 24)},
        16: {'gen': 197, 'k0': 0.053,
             'FULL': {67.5: (0.656, 129, 60),
                      75: (0.156, 26, 1)},
             'S0': {67.5: (0.651, 128), 75: (0.116, 18)},
             'A1': (0.037, 0)}}


def collider_pair(d, n_vars):
    lit, ym, full = d['lit'], d['ym'], d['full']
    n = M.N_TRAIN
    ones = [lit[v] for v in range(n_vars)]
    py1 = ym.bit_count() / n
    best, best_s = None, -9e9
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            # marginalna TV ovisnost
            marg = 0.0
            for a in (0, 1):
                ma = ones[i] if a else (~ones[i] & full)
                pa = ma.bit_count() / n
                for b in (0, 1):
                    mb = ones[j] if b else (~ones[j] & full)
                    pb = mb.bit_count() / n
                    marg += abs((ma & mb).bit_count() / n
                                - pa * pb)
            marg /= 2
            cond = 0.0
            for yv in (0, 1):
                my = ym if yv else (~ym & full)
                ny = my.bit_count()
                if ny == 0:
                    continue
                tv = 0.0
                for a in (0, 1):
                    ma = (ones[i] if a else
                          (~ones[i] & full)) & my
                    pa = ma.bit_count() / ny
                    for b in (0, 1):
                        mb = (ones[j] if b else
                              (~ones[j] & full)) & my
                        pb = mb.bit_count() / ny
                        tv += abs((ma & mb).bit_count() / ny
                                  - pa * pb)
                cond += (ny / n) * tv / 2
            s = cond - marg
            if s > best_s:
                best_s, best = s, (i, j)
    return best, best_s


def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    base = L6.Base(k, d, pool, state)
    breps = L7.beam_reps(base)
    beam_idx = sorted(base.beam_set)
    ref_best, _ = L6.Selector(
        base, envs[ID.name(50)]).select(L6.V())
    ref_leader = ref_best[2]
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    res = {'generated': generated,
           'K0_cf': float(AB.metrics(base_e, d)['cf'])}

    cand = []
    for i in beam_idx:
        items = breps[i]
        e_v, s_v = min(items, key=lambda t: (
            base.varmask(t[0]).bit_count(), t[1]))
        cand.append((i, e_v, s_v, 'varrep'))
        for e, s in items:
            cand.append((i, e, s, 'allrep'))
    met_cache = {}
    def met(e):
        v = met_cache.get(e)
        if v is None:
            try:
                m = AB.metrics(e, d)
                v = (float(m['cf']), bool(m['equiv']))
            except ZeroDivisionError:
                v = (0.0, bool(AB.is_equiv(e)))
            met_cache[e] = v
        return v
    cf = np.array([met(e)[0] for _, e, _, _ in cand])
    equiv = np.array([met(e)[1] for _, e, _, _ in cand])
    seq = np.array([s for _, _, s, _ in cand], dtype=float)
    mask_i = np.array([c[0] for c in cand])
    kind = np.array([c[3] for c in cand])
    vmask = np.array([base.varmask(e) for _, e, _, _ in cand])
    nvar = np.array([int(v).bit_count() for v in vmask],
                    dtype=float)
    size = np.array([base.expr_sz(e) for _, e, _, _ in cand],
                    dtype=float)
    errA = base.errA[mask_i]
    n_vars = 2 + k
    # |corr(var,y)| na train
    lit, ym, full = d['lit'], d['ym'], d['full']
    n = M.N_TRAIN
    py = ym.bit_count() / n
    acorr = []
    for v in range(n_vars):
        px = lit[v].bit_count() / n
        pxy = (lit[v] & ym).bit_count() / n
        den = (px * (1 - px) * py * (1 - py)) ** 0.5
        acorr.append(abs((pxy - px * py) / den) if den else 0.0)
    corrpen = np.zeros(len(cand))
    for v in range(n_vars):
        has = ((vmask >> v) & 1).astype(float)
        corrpen += has * acorr[v]
    corrpen = corrpen / np.maximum(nvar, 1)
    pair, pair_s = collider_pair(d, n_vars)
    pair_mask = (1 << pair[0]) | (1 << pair[1])
    in_pair = (vmask & ~pair_mask) == 0
    res['collider_pair'] = list(pair)
    res['collider_true'] = bool(pair == (0, 1))

    def pick(score, allowed):
        idx = np.where(allowed)[0]
        return idx[np.lexsort((seq[idx], score[idx]))[0]]

    def record(j):
        return {'cf': float(cf[j]), 'equiv': bool(equiv[j]),
                'I': bool(cand[j][1] == ref_leader),
                'nvar': float(nvar[j])}

    ms = kind == 'allrep'
    vr = kind == 'varrep'
    # fold / bootstrap glasovanje (samo train)
    errmask = {i: base.masks[i] ^ ym for i in beam_idx}
    rng = random.Random(20262400 + 1000 * k + rep)
    order = list(range(n)); rng.shuffle(order)
    folds = []
    for f in range(5):
        fm = 0
        for t in order[f * 32:(f + 1) * 32]:
            fm |= 1 << t
        folds.append(fm)
    def vote(sub_masks, denom):
        votes = Counter()
        for sm in sub_masks:
            e_sub = np.array(
                [(errmask[i] & sm).bit_count() / denom
                 for i in beam_idx])
            pos = {i: t for t, i in enumerate(beam_idx)}
            score = np.array([e_sub[pos[i]] for i in mask_i]) \
                + 0.008 * size
            j = pick(score, ms)
            votes[cand[j][1]] += 1
        full_score = errA + 0.008 * size
        best_e, best_key = None, None
        for e, c in votes.items():
            js = [j for j in range(len(cand))
                  if cand[j][1] == e and kind[j] == 'allrep']
            j0 = min(js, key=lambda j: (full_score[j], seq[j]))
            key = (-c, full_score[j0], seq[j0])
            if best_key is None or key < best_key:
                best_key, best_e = key, j0
        return best_e
    fold_masks = [full & ~fm for fm in folds]
    j_fold = vote(fold_masks, 128)
    boot_masks = []
    for _ in range(25):
        sm = 0
        for t in rng.sample(range(n), 80):
            sm |= 1 << t
        boot_masks.append(sm)
    j_boot = vote(boot_masks, 80)

    picks = {
        'A1_RELA': pick(errA / 2, ms),
        'X1_SPARSE2': pick(errA, ms & (nvar <= 2)),
        'X2_SPARSE3': pick(errA, ms & (nvar <= 3)),
        'X3_MDL02': pick(errA + 0.02 * size, ms),
        'X4_MDL04': pick(errA + 0.04 * size, ms),
        'X5_NVAR03': pick(errA + 0.03 * nvar, ms),
        'X6_COLLIDER': pick(errA, ms & in_pair)
            if (ms & in_pair).any()
            else pick(errA, ms & (nvar <= 2)),
        'X7_CORRPEN': pick(errA + 0.10 * corrpen, ms),
        'X8_FOLDVOTE': j_fold,
        'X9_BOOTVOTE': j_boot,
        'X10_SPARSE2_C6': pick(errA, vr & (nvar <= 2)),
        'X11_COLLIDER_C6': pick(errA, vr & in_pair)
            if (vr & in_pair).any()
            else pick(errA, vr & (nvar <= 2)),
    }
    res['RELX'] = {nm: record(j) for nm, j in picks.items()}
    for w in CELLS:
        env = envs[ID.name(w)]
        ee = L7.EnvErr(env)
        errB = np.array([ee.err(e) for _, e, _, _ in cand])
        cell = {'S0': record(pick(errB / 2, ms))}
        sel = L6.Selector(base, env)
        best, mem = sel.select(L6.V())
        r = AB.metrics(best[2], d)
        cell['FULL'] = {'cf': float(r['cf']),
                        'equiv': bool(r['equiv']),
                        'I': bool(best[2] == ref_leader),
                        'Q': len(mem)}
        res[f'W{w}'] = cell
    return res


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    k0 = np.array([r['K0_cf'] for r in reps])
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated "
          f"{gen}/{REPL[k]['gen']} K0 {k0.mean():.3f} ===")
    assert gen == REPL[k]['gen']
    assert round(float(k0.mean()), 3) == REPL[k]['k0']
    for w in CELLS:
        full = [r[f'W{w}']['FULL'] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in full])), 3),
               sum(x['equiv'] for x in full),
               sum(x['Q'] <= 2 for x in full))
        assert got == REPL[k]['FULL'][w], (w, got)
        s0 = [r[f'W{w}']['S0'] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in s0])), 3),
               sum(x['equiv'] for x in s0))
        assert got == REPL[k]['S0'][w], (w, got)
    a1 = [r['RELX']['A1_RELA'] for r in reps]
    got = (round(float(np.mean([x['cf'] for x in a1])), 3),
           sum(x['equiv'] for x in a1))
    assert got == REPL[k]['A1'], got
    print('replikacije OK; collider par tocno (0,1): '
          f"{sum(r['collider_true'] for r in reps)}/{REPS}")
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'collider_true_n': int(sum(r['collider_true']
                                      for r in reps)),
           'cells': {}}
    rng = np.random.default_rng(20262500 + k)
    B = 10000
    idx = rng.integers(0, REPS, size=(B, REPS))
    for w in CELLS:
        full_cf = np.array([r[f'W{w}']['FULL']['cf']
                            for r in reps])
        s0_cf = np.array([r[f'W{w}']['S0']['cf'] for r in reps])
        s0_eq = np.mean([r[f'W{w}']['S0']['equiv']
                         for r in reps])
        denom = full_cf.mean() - k0.mean()
        cell = {'S0': {'cf': float(s0_cf.mean()),
                       'equiv': float(s0_eq)}}
        print(f"-- W{w} FULL {full_cf.mean():.3f} "
              f"S0 {s0_cf.mean():.3f} ekviv {s0_eq:.3f}")
        for nm in ['A1_RELA'] + ALTS:
            rows = [r['RELX'][nm] for r in reps]
            CF = np.array([x['cf'] for x in rows])
            EQ = np.array([x['equiv'] for x in rows],
                          dtype=float)
            II = np.array([x['I'] for x in rows], dtype=float)
            d = CF - s0_cf
            db = d[idx].mean(axis=1)
            ci = [float(np.percentile(db, 2.5)),
                  float(np.percentile(db, 97.5))]
            p = float(2 * min(np.mean(db <= 0),
                              np.mean(db >= 0)))
            cell[nm] = {
                'cf': float(CF.mean()), 'equiv': float(EQ.mean()),
                'equiv_n': int(EQ.sum()), 'I': float(II.mean()),
                'tr': float((CF.mean() - k0.mean()) / denom),
                'diff_s0': float(d.mean()), 'diff_ci': ci,
                'p': max(p, 1 / B),
                'nvar_mean': float(np.mean([x['nvar']
                                            for x in rows]))}
            print(f"{nm:<16} CF {cell[nm]['cf']:.3f} ekviv "
                  f"{cell[nm]['equiv_n']:3d} I {cell[nm]['I']:.3f} "
                  f"TR {cell[nm]['tr']:+.3f} dS0 "
                  f"{cell[nm]['diff_s0']:+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}] "
                  f"nvar {cell[nm]['nvar_mean']:.2f}")
        out['cells'][str(w)] = cell
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('Potraga REL_X, 200 ponavljanja po k, kriteriji '
          'prije pokretanja, prijedlog nije kanon'
          + (' [QUICK 2]' if quick else ''), flush=True)
    results = {}
    for k in ks:
        data = gen_data(k)
        envs = ID.gen_envs_grid(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep])
                for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'], r['collider_pair'],
                      {nm: round(r['RELX'][nm]['cf'], 3)
                       for nm in ALTS})
            continue
        cache = f'{HERE}/cache_relx_k{k}.json'
        reps = json.load(open(cache)) if os.path.exists(cache) \
            else []
        print(f'Cache k={k}: {len(reps)}/{REPS}', flush=True)
        with Pool(int(os.environ.get('POOL_N', '4'))) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 10]
                reps.extend(p.map(run_rep, chunk))
                json.dump(reps, open(cache, 'w'))
                print(f'Napredak k={k}: {len(reps)}/{REPS}',
                      flush=True)
        results[k] = analyze(k, reps)
    if quick:
        return
    fam, labels = [], []
    for k in (8, 16):
        for nm in ALTS:
            fam.append(results[k]['cells']['67.5'][nm]['p'])
            labels.append(f'k{k}_{nm}')
    adj = holm(fam)
    print('\n=== Holm obitelj REL_X W67.5 (22) ===')
    for lab, p, a in zip(labels, fam, adj):
        print(f'{lab}: p={p:.4f} Holm={a:.4f}')
    repro = {}
    for nm in ALTS:
        repro[nm] = all(
            results[k]['cells']['67.5'][nm]['cf'] >=
            results[k]['cells']['67.5']['S0']['cf'] - 0.02
            and results[k]['cells']['67.5'][nm]['equiv'] >=
            results[k]['cells']['67.5']['S0']['equiv'] - 0.05
            for k in (8, 16))
        print(f'reproducira {nm}: {repro[nm]}')
    fals = [nm for nm in ALTS if repro[nm]]
    if fals:
        verdict = (f'REL_B FALSIFICIRAN (u ovom aparatu): '
                   f'{fals} bez REL_B reproduciraju S0 na '
                   'oba k')
    else:
        verdict = ('REL_X NIJE PRONADJEN: nijedna '
                   'alternativa bez REL_B ne reproducira '
                   'S0 na oba k')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)
    json.dump({'results': results,
               'holm': dict(zip(labels, adj)),
               'reproduces': repro, 'verdict': verdict},
              open(f'{HERE}/rezultati_relx_search.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
