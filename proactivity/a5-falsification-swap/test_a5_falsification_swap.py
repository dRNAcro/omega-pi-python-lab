#!/usr/bin/env python3
"""
Falsifikacija zamjenjivosti (O1-O3,O8) - STVARNO,
PRIJEDLOG, nije kanon. 2026-12-16. Copilot AR130:
najjaci falsifikator = sustav bez REL_B (ili bez
ConPsi) koji reproducira S0 (CF/TR/I/ekviv).
Operacionalizacija zakljucana PRIJE pokretanja:
  Aparat/CRN isti LI-3..LI-14: 200 ponavljanja po k,
  k=8 BEAM=128 / k=16 BEAM=512, CORR=4, primarno
  W67.5, sekundarno W75, W50 FULL vodja za I.
  S0 = LI-7 S0_STRICT (beam maske, min-size rep,
  argmin errB/2, tie seq).
  Alternativni REL (ConPsi fiksan):
   A1_RELA: score errA/2 (samo train relacija)
   A2_VAR: score (nvar, seq) sparsity bez oznaka
   A3_RAND: slucajan score po maski
   A4_PERM: permutirane oznake okoline (=LI-7 K1)
   A5_VARPERM: identiteti varijabli permutirani
   A6_FRESH: errB na svjezem nezavisnom uzorku iste
     okoline (pozitivna kontrola, NIJE falsifikator:
     ista relacija, drugi pokazivaci)
  Alternativni ConPsi (REL_B fiksan, argmin errB/2):
   C1_POOL: pool (train-best) reprezentant maske
   C2_RANDREP: slucajan min-size rep po maski
   C3_MAXSEQ: max-seq min-size rep
   C4_MINSEQ: jedan min-seq rep po maski (retrieval
     bez izbora reprezentanta po errB)
   C5_PERM: permutirano mapiranje (=LI-7 K2)
   C6_VARREP: rep s min nvar, tie seq
  Kombinacije bez obje komponente:
   X1_VAR_VARREP: A2 score + C6 rep
   X2_RELA_POOL: A1 score + C1 rep
  Metrike CF, ekviv udio, I (vodja=W50 FULL vodja),
  TR prema FULL/K0, uparena razlika CF alt-S0,
  bootstrap 10000, Holm obitelj falsifikatora
  (A1-A5,C1-C6,X1,X2 = 13 x 2 k = 26).
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 0.872/172/141 i 0.656/129/60,
  W75 0.488/92/38 i 0.156/26/1; K0 0.159/0.053;
  S0 W67.5 0.846/167 i 0.651/128, W75 0.396/72 i
  0.116/18; A4=K1 0.068/2 i 0.036/0; C5=K2
  0.416/57 i 0.061/0 (W67.5).
  REPRODUCIRA (falsifikacija): srednji CF >= CF(S0)
  -0.02 I ekviv udio >= ekviv(S0)-0.05, na OBA k
  (W67.5). A6 se ne broji.
  FALSIFICIRANO ako ijedan falsifikator reproducira.
  INACE: zamjenjivost nije pokazana ovim skupom
  alternativa (ne dokaz jedinstvenosti).
Ograde: alternative izbor dizajnera; beam/generator
nose train kontekst pa A1 nije cista nula; ista
data/CRN; jedna os CORR=4; beam raste s k.
"""
import json, os, random, sys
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
from test_a5_coverage_scaling import gen_data, masks_of
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = [67.5, 75]
ALTS = ['A1_RELA', 'A2_VAR', 'A3_RAND', 'A4_PERM',
        'A5_VARPERM', 'C1_POOL', 'C2_RANDREP',
        'C3_MAXSEQ', 'C4_MINSEQ', 'C5_PERM',
        'C6_VARREP', 'X1_VAR_VARREP', 'X2_RELA_POOL']
REPL = {8: {'gen': 196, 'k0': 0.159,
            'FULL': {67.5: (0.872, 172, 141),
                     75: (0.488, 92, 38)},
            'S0': {67.5: (0.846, 167), 75: (0.396, 72)},
            'A4_PERM': (0.068, 2), 'C5_PERM': (0.416, 57)},
        16: {'gen': 197, 'k0': 0.053,
             'FULL': {67.5: (0.656, 129, 60),
                      75: (0.156, 26, 1)},
             'S0': {67.5: (0.651, 128), 75: (0.116, 18)},
             'A4_PERM': (0.036, 0), 'C5_PERM': (0.061, 0)}}


def fresh_env(k, w, seed):
    rng = random.Random(seed)
    spur = list(range(2, 2 + k))
    X, y = [], []
    for _ in range(80):
        a, c = rng.randrange(2), rng.randrange(2)
        lab = a ^ c
        u_spur = [rng.random() for _ in spur]
        u_noise = rng.random()
        u_flip = [rng.random(), rng.random()]
        x = [a, c] + [0] * k
        if u_flip[0] < 0.04:
            x[0] = 1 - x[0]
        if u_flip[1] < 0.04:
            x[1] = 1 - x[1]
        for idx, j in enumerate(spur):
            x[j] = lab if u_spur[idx] < w / 100 else 1 - lab
        yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
        X.append(x); y.append(yy)
    lit, ym, full = masks_of(X, y, 2 + k)
    return (lit, ym, full, 80)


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

    def seed(tag):
        return 20261500 + 100000 * k + 100 * rep + tag

    # kandidati: (mask_i, expr, seq, vrsta)
    cand = []
    for i in beam_idx:
        items = breps[i]
        cand.append((i, items[0][0], items[0][1], 'minseq'))
        cand.append((i, base.pool_expr[i], base.min_seq[i],
                     'pool'))
        mx = max(items, key=lambda t: t[1])
        cand.append((i, mx[0], mx[1], 'maxseq'))
        rng_r = random.Random(seed(31) + i)
        e_r, s_r = items[rng_r.randrange(len(items))]
        cand.append((i, e_r, s_r, 'randrep'))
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
    nvar = np.array([base.varmask(e).bit_count()
                     for _, e, _, _ in cand], dtype=float)
    errA = base.errA[mask_i]
    rng2 = random.Random(seed(2))
    perm_idx = beam_idx[:]
    rng2.shuffle(perm_idx)
    perm_map = dict(zip(beam_idx, perm_idx))
    # permutirani ConPsi: minseq rep tudje maske
    perm_allowed = np.zeros(len(cand), dtype=bool)
    minseq_of = {}
    for j, c in enumerate(cand):
        if c[3] == 'minseq':
            minseq_of[c[0]] = j
    for i in beam_idx:
        perm_allowed[minseq_of[perm_map[i]]] = True
    rng3 = random.Random(seed(33))
    rand_score_map = {i: rng3.random() for i in range(len(base.masks))}
    rand_score = np.array([rand_score_map[i] for i in mask_i])

    def pick(score, allowed):
        idx = np.where(allowed)[0]
        return idx[np.lexsort((seq[idx], score[idx]))[0]]

    def record(j):
        return {'cf': float(cf[j]), 'equiv': bool(equiv[j]),
                'I': bool(cand[j][1] == ref_leader)}

    for w in CELLS:
        env = envs[ID.name(w)]
        ee = L7.EnvErr(env)
        errB = np.array([ee.err(e) for _, e, _, _ in cand])
        ee_p = L7.EnvErr(AB.permuted_env(env, seed(1)))
        errBp = np.array([ee_p.err(e) for _, e, _, _ in cand])
        ee_v = L7.EnvErr(L7.varperm_env(env, seed(34)))
        errBv = np.array([ee_v.err(e) for _, e, _, _ in cand])
        ee_f = L7.EnvErr(fresh_env(k, w, seed(35)))
        errBf = np.array([ee_f.err(e) for _, e, _, _ in cand])
        ms = kind == 'allrep'
        picks = {
            'S0': pick(errB / 2, ms),
            'A1_RELA': pick(errA / 2, ms),
            'A2_VAR': pick(nvar, ms),
            'A3_RAND': pick(rand_score, ms),
            'A4_PERM': pick(errBp / 2, ms),
            'A5_VARPERM': pick(errBv / 2, ms),
            'A6_FRESH': pick(errBf / 2, ms),
            'C1_POOL': pick(errB / 2, kind == 'pool'),
            'C2_RANDREP': pick(errB / 2, kind == 'randrep'),
            'C3_MAXSEQ': pick(errB / 2, kind == 'maxseq'),
            'C4_MINSEQ': pick(errB / 2, kind == 'minseq'),
            'C5_PERM': pick(errB / 2, perm_allowed),
            'C6_VARREP': pick(errB / 2, kind == 'varrep'),
            'X1_VAR_VARREP': pick(nvar, kind == 'varrep'),
            'X2_RELA_POOL': pick(errA / 2, kind == 'pool'),
        }
        cell = {n: record(j) for n, j in picks.items()}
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
    for name in ('A4_PERM', 'C5_PERM'):
        rows = [r['W67.5'][name] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               sum(x['equiv'] for x in rows))
        assert got == REPL[k][name], (name, got)
    print('replikacije OK')
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'cells': {}}
    rng = np.random.default_rng(20262300 + k)
    B = 10000
    idx = rng.integers(0, REPS, size=(B, REPS))
    for w in CELLS:
        names = ['FULL', 'S0', 'A6_FRESH'] + ALTS
        CF = {n: np.array([r[f'W{w}'][n]['cf'] for r in reps])
              for n in names}
        EQ = {n: np.array([r[f'W{w}'][n]['equiv']
                           for r in reps], dtype=float)
              for n in names}
        II = {n: np.array([r[f'W{w}'][n]['I'] for r in reps],
                          dtype=float) for n in names}
        denom = CF['FULL'].mean() - k0.mean()
        cell = {}
        print(f"-- W{w} FULL {CF['FULL'].mean():.3f} "
              f"S0 {CF['S0'].mean():.3f} ekviv "
              f"{EQ['S0'].mean():.3f} I {II['S0'].mean():.3f}")
        for n in names:
            d = CF[n] - CF['S0']
            db = d[idx].mean(axis=1)
            ci = [float(np.percentile(db, 2.5)),
                  float(np.percentile(db, 97.5))]
            p = float(2 * min(np.mean(db <= 0),
                              np.mean(db >= 0)))
            cell[n] = {
                'cf': float(CF[n].mean()),
                'equiv': float(EQ[n].mean()),
                'equiv_n': int(EQ[n].sum()),
                'I': float(II[n].mean()),
                'tr': float((CF[n].mean() - k0.mean()) / denom),
                'diff_s0': float(d.mean()), 'diff_ci': ci,
                'p': max(p, 1 / B)}
            print(f"{n:<14} CF {cell[n]['cf']:.3f} ekviv "
                  f"{cell[n]['equiv_n']:3d} I {cell[n]['I']:.3f} "
                  f"TR {cell[n]['tr']:+.3f} dS0 "
                  f"{cell[n]['diff_s0']:+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}]")
        out['cells'][str(w)] = cell
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('Falsifikacija zamjenjivosti, 200 ponavljanja '
          'po k, kriteriji prije pokretanja, prijedlog '
          'nije kanon' + (' [QUICK 2]' if quick else ''),
          flush=True)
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
                print(k, r['generated'],
                      {w: round(r[f'W{w}']['S0']['cf'], 3)
                       for w in CELLS})
            continue
        cache = f'{HERE}/cache_swap_k{k}.json'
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
        for n in ALTS:
            fam.append(results[k]['cells']['67.5'][n]['p'])
            labels.append(f'k{k}_{n}')
    adj = holm(fam)
    print('\n=== Holm obitelj falsifikatora W67.5 (26) ===')
    for lab, p, a in zip(labels, fam, adj):
        print(f'{lab}: p={p:.4f} Holm={a:.4f}')
    repro = {}
    for n in ALTS + ['A6_FRESH']:
        repro[n] = all(
            results[k]['cells']['67.5'][n]['cf'] >=
            results[k]['cells']['67.5']['S0']['cf'] - 0.02
            and results[k]['cells']['67.5'][n]['equiv'] >=
            results[k]['cells']['67.5']['S0']['equiv'] - 0.05
            for k in (8, 16))
        print(f'reproducira {n}: {repro[n]}')
    fals = [n for n in ALTS if repro[n]]
    if fals:
        verdict = (f'FALSIFICIRANO: {fals} reproduciraju '
                   'S0 bez komponente na oba k')
    else:
        verdict = ('ZAMJENJIVOST NIJE POKAZANA: nijedna '
                   'alternativa bez REL_B/ConPsi ne '
                   'reproducira S0 na oba k')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)
    json.dump({'results': results,
               'holm': dict(zip(labels, adj)),
               'reproduces': repro, 'verdict': verdict},
              open(f'{HERE}/rezultati_falsification_swap.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
