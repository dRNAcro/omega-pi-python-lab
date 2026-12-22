#!/usr/bin/env python3
"""
LI-8 operator test - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Copilot AR123: LI-7 S0=REL_B+ConPsi nuzan
i dostatan, redoslijed (K7) bitan. LI-8 pitanje nije
STO je jezgra nego KAKO djeluje: je li jezgra operator
ili objekt? Tri varijante: REL_B->ConPsi,
ConPsi->REL_B, iterativni REL_B<->ConPsi; mjere
CF/TR/I/AUC.
Operacionalizacija zakljucana PRIJE pokretanja (protokol
nije definirao aparatne detalje; K7 leksikografski
velicina->errB bio je djelomicno trivijalan, ovdje se
ne koristi):
  Aparat/CRN isti kao LI-3..LI-7: 200 ponavljanja po k,
  k=8 BEAM=128 / k=16 BEAM=512, CORR=4, search stvarno
  ponovno izveden po ponavljanju. Primarno W67.5,
  sekundarno W75, W50 FULL referenca za I_vodja.
  Ista data/CRN, nije svjeza potvrda.
  Po beam maski dva scorea (oba errB, razlicit
  reprezentant):
   REL score = errB(pool reprezentanta maske)
     (jedan reprezentant prije ConPsi retrievala);
   CON score = min errB medju min-size reprezentantima
     maske (ConPsi dedup/retrieval; vodja je taj
     reprezentant, tie seq).
  S0_REF = argmin CON score medju svim beam maskama
  (= LI-7 S0_STRICT, replikacija). FULL puni aparat.
  Tri operator varijante, primarni shortlist M=8 maski,
  osjetljivost M=4 i M=16 (samo W67.5, opisno):
   OP_REL_CON (REL_B->ConPsi): shortlist top-M maski po
     REL scoreu, zatim ConPsi retrieval i konacni izbor
     argmin CON score u shortlistu.
   OP_CON_REL (ConPsi->REL_B): ConPsi retrieval za sve
     maske, shortlist top-M po CON scoreu, konacni
     izbor maske argmin REL score u shortlistu; vodja
     min-size reprezentant izabrane maske.
   OP_ITER (iterativni REL_B<->ConPsi): naizmjence
     zadrzi gornju polovicu maski po REL pa po CON
     scoreu dok ne ostane <=M maski, konacni izbor
     argmin CON. Osjetljivost OP_ITER_CON_FIRST:
     iteracija pocinje CON korakom (opisno).
  Vodja uvijek min-size reprezentant izabrane maske,
  pa se varijante razlikuju samo izborom maske, ne
  klasom vodje. Tie-break seq/min_seq, zatim indeks.
  Metrike: CF, ekviv, TR retencija Delta_core prema
  FULL istoj celiji (K0 MDL baza), I_vodja (vodja =
  W50 FULL vodja), velicina vodje, AUC(-errB vodje ->
  ekviv) zajednicka ljestvica i AUC(I_vodja -> ekviv)
  unutar celije, uparene CF razlike medju varijantama,
  bootstrap CI 10000, Holm primarna obitelj
  (A-B, ITER-A, ITER-B) x 2 k = 6 razlika, W67.5 M=8.
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 0.872/172/141 i 0.656/129/60,
  W75 0.488/92/38 i 0.156/26/1; S0_REF W67.5 CF/ekviv
  0.846/167 i 0.651/128, W75 0.396/72 i 0.116/18;
  K0 CF 0.159/0.053.
  Redoslijed bitan (operator): |CF(OP_REL_CON)-
  CF(OP_CON_REL)|>=0.02 i upareni CI95 bez 0 na oba k
  (W67.5, M=8); smjer se izvjestava.
  Iterativna prednost: CF(OP_ITER)-max(CF(A),CF(B))
  >=0.02 i CI prema svakoj pojedinacno donja >0 na
  oba k. Iteracija prati bolji redoslijed ako je
  CF(ITER) unutar 0.02 od max(A,B) na oba k.
  Komutativnost (objekt/skup, ne operator u ovoj
  operacionalizaciji): sve tri parne razlike <0.02
  po apsolutnoj vrijednosti na oba k.
  Retencija dostatnosti: TR>=0.50 po varijanti/k.
  LI-8 operator PODRZAN samo ako redoslijed bitan na
  oba k; iterativna prednost zasebna presuda.
Ograde unaprijed: REL/CON scoreovi dijele errB i
okolinu, razlikuju se reprezentantom; shortlist M
izbor dizajnera (osjetljivost 4/16); generator/beam
nose train kontekst; ista data/CRN; jedna os CORR=4;
beam raste s k; AUC(I) binarni I; dostatnost u
selekciji, ne generaciji.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
for _p in ('a5-li7-sufficiency', 'a5-li6-minimal',
           'a5-identity-rc', 'a5-ablation-w675-w85',
           'a5-coverage-scaling', 'a5-cf-multi',
           'a5-adversarial', 'a5-q-gate', 'a5-retention'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_li7_sufficiency as L7
import test_a5_li6_minimal as L6
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
from test_a5_coverage_scaling import gen_data
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
REPL = L6.REPL
S0_REPL = {8: {67.5: (0.846, 167), 75: (0.396, 72)},
           16: {67.5: (0.651, 128), 75: (0.116, 18)}}
OPS = ['OP_REL_CON', 'OP_CON_REL', 'OP_ITER']
SENS = [f'{o}_M{m}' for o in OPS for m in (4, 16)] + \
       ['OP_ITER_CON_FIRST']


def mask_scores(base, breps, ee):
    """i -> (rel, con, con_expr, con_seq)."""
    out = {}
    for i in base.beam_set:
        con_e, con_seq = min(breps[i],
                             key=lambda t: (ee.err(t[0]), t[1]))
        out[i] = (ee.err(base.pool_expr[i]), ee.err(con_e),
                  con_e, con_seq)
    return out


def top_m(idxs, scores, which, base, m):
    if which == 'rel':
        key = lambda i: (scores[i][0], base.min_seq[i], i)
    else:
        key = lambda i: (scores[i][1], scores[i][3], i)
    return sorted(idxs, key=key)[:m]


def pick(idxs, scores, which, base):
    return top_m(idxs, scores, which, base, 1)[0]


def op_variant(name, scores, base, m=8):
    idxs = sorted(scores)
    if name == 'OP_REL_CON':
        return pick(top_m(idxs, scores, 'rel', base, m),
                    scores, 'con', base)
    if name == 'OP_CON_REL':
        return pick(top_m(idxs, scores, 'con', base, m),
                    scores, 'rel', base)
    # iterativne varijante
    first = 'con' if name == 'OP_ITER_CON_FIRST' else 'rel'
    second = 'rel' if first == 'con' else 'con'
    cur = idxs
    while len(cur) > m:
        cur = top_m(cur, scores, first, base,
                    (len(cur) + 1) // 2)
        if len(cur) <= m:
            break
        cur = top_m(cur, scores, second, base,
                    (len(cur) + 1) // 2)
    return pick(cur, scores, 'con', base)


def record(e, d, ref_leader, base, leader_errb=None):
    met = AB.metrics(e, d)
    r = {'cf': float(met['cf']), 'equiv': bool(met['equiv']),
         'size': int(base.expr_sz(e)),
         'I_leader': bool(e == ref_leader)}
    if leader_errb is not None:
        r['leader_errb'] = float(leader_errb)
    return r


def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    base = L6.Base(k, d, pool, state)
    breps = L7.beam_reps(base)
    ref_best, _ = L6.Selector(base, envs[ID.name(50)]).select(
        L6.V())
    ref_leader = ref_best[2]
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    bm = AB.metrics(base_e, d)
    res = {'generated': generated,
           'K0': {'cf': float(bm['cf']),
                  'equiv': bool(bm['equiv'])}}
    for w in (67.5, 75):
        env = envs[ID.name(w)]
        ee = L7.EnvErr(env)
        sel = L6.Selector(base, env)
        best, mem = sel.select(L6.V())
        r = record(best[2], d, ref_leader, base)
        r['Q'] = len(mem)
        res[f'W{w}_FULL'] = r
        scores = mask_scores(base, breps, ee)
        s0_i = pick(sorted(scores), scores, 'con', base)
        res[f'W{w}_S0_REF'] = record(
            scores[s0_i][2], d, ref_leader, base,
            scores[s0_i][1])
        for name in OPS:
            i = op_variant(name, scores, base, 8)
            res[f'W{w}_{name}'] = record(
                scores[i][2], d, ref_leader, base,
                scores[i][1])
        if w == 67.5:
            for name in SENS:
                if name == 'OP_ITER_CON_FIRST':
                    i = op_variant(name, scores, base, 8)
                else:
                    base_name, m = name.rsplit('_M', 1)
                    i = op_variant(base_name, scores, base,
                                   int(m))
                res[f'W{w}_{name}'] = record(
                    scores[i][2], d, ref_leader, base,
                    scores[i][1])
    return res


def boot_mean_ci(a, seed, B=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)),
            float(np.percentile(bm, 97.5))], bm


def boot_ratio(num, den, seed, B=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    r = r[np.isfinite(r)]
    return [float(np.percentile(r, 2.5)),
            float(np.percentile(r, 97.5))]


def auc(scores, labels):
    return L6.auc(scores, labels)


def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated "
          f"{gen}/{REPL[k]['gen']} ===")
    assert gen == REPL[k]['gen']
    k0 = np.array([r['K0']['cf'] for r in reps])
    print(f"K0 CF {k0.mean():.3f}/{REPL[k]['k0']}")
    assert round(float(k0.mean()), 3) == REPL[k]['k0']
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'cells': {}, 'diffs': {}}
    for w in (67.5, 75):
        full = [r[f'W{w}_FULL'] for r in reps]
        cf = float(np.mean([x['cf'] for x in full]))
        eq = sum(x['equiv'] for x in full)
        acc = sum(x['Q'] <= 2 for x in full)
        exp = REPL[k][w]
        ok = (round(cf, 3), eq, acc) == exp
        print(f"Replikacija W{w} FULL CF {cf:.3f}/{exp[0]} "
              f"ekviv {eq}/{exp[1]} accept {acc}/{exp[2]} -> "
              f"{'OK' if ok else 'ODSTUPANJE'}")
        assert ok
        s0 = [r[f'W{w}_S0_REF'] for r in reps]
        s0cf = float(np.mean([x['cf'] for x in s0]))
        s0eq = sum(x['equiv'] for x in s0)
        exp0 = S0_REPL[k][w]
        ok0 = (round(s0cf, 3), s0eq) == exp0
        print(f"Replikacija W{w} S0_REF CF {s0cf:.3f}/"
              f"{exp0[0]} ekviv {s0eq}/{exp0[1]} -> "
              f"{'OK' if ok0 else 'ODSTUPANJE'}")
        assert ok0
        den = np.array([x['cf'] for x in full]) - k0
        names = ['FULL', 'S0_REF'] + OPS + \
            (SENS if w == 67.5 else [])
        cell = {}
        for name in names:
            rows = [r[f'W{w}_{name}'] for r in reps]
            cfs = np.array([x['cf'] for x in rows])
            dcore = cfs - k0
            dci, _ = boot_mean_ci(dcore, 20261610 + k)
            labels = [x['equiv'] for x in rows]
            cell[name] = {
                'cf': float(cfs.mean()),
                'equiv_n': int(sum(labels)),
                'size': float(np.mean([x['size']
                                       for x in rows])),
                'I_leader': float(np.mean(
                    [x['I_leader'] for x in rows])),
                'dcore': float(dcore.mean()),
                'dcore_ci': dci,
                'tr': float(dcore.mean() / den.mean()),
                'tr_ci': boot_ratio(dcore, den, 20261630 + k),
                'auc_neg_errb': auc(
                    [-x['leader_errb'] for x in rows], labels)
                if 'leader_errb' in rows[0] else None,
                'auc_I': auc([float(x['I_leader'])
                              for x in rows], labels),
            }
            c = cell[name]
            print(f"W{w} {name:20s} CF {c['cf']:.3f} ekviv "
                  f"{c['equiv_n']:3d} size {c['size']:.2f} "
                  f"Ivod {c['I_leader']:.3f} TR {c['tr']:.3f} "
                  f"CI[{c['tr_ci'][0]:.3f},{c['tr_ci'][1]:.3f}] "
                  f"AUCerr {c['auc_neg_errb']} "
                  f"AUCI {c['auc_I']}")
        out['cells'][str(w)] = cell
        # uparene razlike medju operatorima (+S0)
        pairs = [('OP_REL_CON', 'OP_CON_REL'),
                 ('OP_ITER', 'OP_REL_CON'),
                 ('OP_ITER', 'OP_CON_REL'),
                 ('OP_REL_CON', 'S0_REF'),
                 ('OP_CON_REL', 'S0_REF'),
                 ('OP_ITER', 'S0_REF')]
        if w == 67.5:
            pairs += [(f'OP_REL_CON_M{m}', f'OP_CON_REL_M{m}')
                      for m in (4, 16)]
            pairs += [('OP_ITER_CON_FIRST', 'OP_ITER')]
        diffs = {}
        for a, b in pairs:
            da = np.array([r[f'W{w}_{a}']['cf'] for r in reps])
            db = np.array([r[f'W{w}_{b}']['cf'] for r in reps])
            diff = da - db
            ci, bm = boot_mean_ci(diff, 20261620 + k)
            diffs[f'{a}-{b}'] = {
                'diff': float(diff.mean()), 'ci': ci,
                'p_le0': float((np.sum(bm <= 0) + 1) /
                               (len(bm) + 1)),
                'p_ge0': float((np.sum(bm >= 0) + 1) /
                               (len(bm) + 1)),
            }
            print(f"W{w} diff {a}-{b}: {diff.mean():+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}]")
        out['diffs'][str(w)] = diffs
    return out


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('LI-8 operator test, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon'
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
                print(k, r['generated'],
                      {key: (round(v['cf'], 3), v['equiv'])
                       for key, v in r.items()
                       if isinstance(v, dict)})
            continue
        cache = f'{HERE}/cache_li8_k{k}.json'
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
    # Holm primarna obitelj W67.5 M=8: 3 para x 2 k,
    # dvostrani p iz bootstrapa
    keys = [(k, p) for k in (8, 16) for p in
            ('OP_REL_CON-OP_CON_REL', 'OP_ITER-OP_REL_CON',
             'OP_ITER-OP_CON_REL')]
    pvals = []
    for k, p in keys:
        d = results[k]['diffs']['67.5'][p]
        pvals.append(min(1.0, 2 * min(d['p_le0'], d['p_ge0'])))
    adj = holm(pvals)
    holm_out = {f'k{k}_{p}': a for (k, p), a in zip(keys, adj)}
    print('\n=== Holm (primarna obitelj 6 razlika) ===')
    for (k, p), pv, a in zip(keys, pvals, adj):
        print(f'k{k} {p}: p={pv:.4f} Holm={a:.4f}')
    order_matters, iter_adv, iter_tracks, commutative = \
        {}, {}, {}, {}
    retention = {}
    for k in (8, 16):
        cell = results[k]['cells']['67.5']
        diffs = results[k]['diffs']['67.5']
        d_ab = diffs['OP_REL_CON-OP_CON_REL']
        order_matters[k] = bool(
            abs(d_ab['diff']) >= 0.02 and
            (d_ab['ci'][0] > 0 or d_ab['ci'][1] < 0))
        best = max(cell['OP_REL_CON']['cf'],
                   cell['OP_CON_REL']['cf'])
        iter_adv[k] = bool(
            cell['OP_ITER']['cf'] - best >= 0.02 and
            diffs['OP_ITER-OP_REL_CON']['ci'][0] > 0 and
            diffs['OP_ITER-OP_CON_REL']['ci'][0] > 0)
        iter_tracks[k] = bool(
            abs(cell['OP_ITER']['cf'] - best) <= 0.02)
        commutative[k] = bool(all(
            abs(diffs[p]['diff']) < 0.02 for p in
            ('OP_REL_CON-OP_CON_REL', 'OP_ITER-OP_REL_CON',
             'OP_ITER-OP_CON_REL')))
        retention[k] = {o: bool(cell[o]['tr'] >= 0.50)
                        for o in OPS}
    if all(order_matters.values()):
        verdict = ('LI-8 OPERATOR PODRZAN: redoslijed '
                   'REL_B/ConPsi bitan na oba k '
                   '(|razlika|>=0.02, CI bez 0)')
    elif all(commutative.values()):
        verdict = ('LI-8 KOMUTATIVNOST: sve razlike <0.02 '
                   'oba k, jezgra kao skup/objekt u ovoj '
                   'operacionalizaciji, ne operator')
    else:
        verdict = ('LI-8 DJELOMICNO: redoslijed nije bitan '
                   'na oba k po kriteriju i nije puna '
                   'komutativnost')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(f'Redoslijed bitan po k: {order_matters}')
    print(f'Iterativna prednost po k: {iter_adv}')
    print(f'Iteracija prati bolji redoslijed po k: '
          f'{iter_tracks}')
    print(f'Komutativnost po k: {commutative}')
    print(f'Retencija TR>=0.5 po k: {retention}')
    print(verdict)
    json.dump({'results': results, 'holm': holm_out,
               'order_matters': order_matters,
               'iter_advantage': iter_adv,
               'iter_tracks_best': iter_tracks,
               'commutative': commutative,
               'retention': retention, 'verdict': verdict},
              open(f'{HERE}/rezultati_li8_operator.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
