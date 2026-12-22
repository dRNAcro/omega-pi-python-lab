#!/usr/bin/env python3
"""
LI-14 drift razdvajanje - STVARNO, PRIJEDLOG, nije
kanon. 2026-12-16. Copilot AR129: LI-13 razliciti
modovi kvara (REL_B litica, ConPsi rana osjetljivost);
LI-14 mjeri zasebno DR_REL(W) i DR_CON(W) kroz cijeli
transferni raspon: tko prvi odlazi - organizacijski
drift ili retrieval drift? Predikcija P3: REL drift
< ConPsi drift.
Operacionalizacija zakljucana PRIJE pokretanja
(protokol nije definirao DR mjere):
  Aparat/CRN isti kao LI-3..LI-13: 200 ponavljanja po
  k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4, mreza
  W50..85 (GRID testa identiteta), search stvarno
  ponovno izveden po ponavljanju. Ista data/CRN, nije
  svjeza potvrda. S0 = LI-7 S0_STRICT.
  Primarno: kontrafaktualni 2x2 faktorijal po W:
   F11 = real REL_B + real ConPsi (=S0)
   F10 = real REL_B + permutiran ConPsi (LI-7 K2)
   F01 = permutiran REL_B (LI-7 K1) + real ConPsi
   F00 = oboje permutirano
  Doprinos komponente u domeni W:
   C_REL(W) = CF(F11)-CF(F01)  (sredine, upareno)
   C_CON(W) = CF(F11)-CF(F10)
  Retencija R_X(W)=C_X(W)/C_X(W50); drift
  DR_X(W)=1-R_X(W). W50x = interpolirani W gdje
  R_X pada na 0.5 (linearna interpolacija; ako ne
  padne do W85, ekstrapolacija zadnjeg segmenta
  ogranicena na [50,95], oznaceno cenzurirano).
  Rani drift: DR_X(W67.5), DR_X(W70).
  Sekundarno (signalne mjere, ne CF redeskripcija):
   AUC_REL(W): po ponavljanju AUC(-errB -> ekviv)
     medju S0 kandidatima (min-size reprezentanti);
     sredina preko ponavljanja s obje klase.
   MARGIN_REL(W): min errB neekviv - min errB ekviv
     kandidata (pozitivno = REL razdvaja).
   COV_S0(W): udio ponavljanja s ekviv kandidatom u
     S0 skupu (retrieval pokrivenost; ne ovisi o W
     osim kroz generaciju - kontrola).
   RETR_COST(W): CF(argmin errB medju pool
     reprezentantima beam maski) - CF(F11); cijena
     ConPsi restrikcije skupa kandidata.
  Bootstrap upareni 10000, fiksni seed. Holm primarna
  obitelj: razlika prijelaza i rana razlika (W67.5)
  x2 k = 4.
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 0.872/172/141 i 0.656/129/60,
  W75 0.488/92/38 i 0.156/26/1, W85 0.071/6/2 i
  0.032/0/0; K0 0.159/0.053; F11=S0 W67.5
  0.846/167 i 0.651/128, W75 0.396/72 i 0.116/18;
  F01(W67.5)=K1 0.068/2 i 0.036/0; F10(W67.5)=K2
  0.416/57 i 0.061/0.
  CON PRVI (P3, retrieval drift veci): W50x_CON <=
  W50x_REL-2.5 i bootstrap CI razlike (CON-REL)
  gornja <0, na oba k.
  REL PRVI: W50x_CON >= W50x_REL+2.5 i CI donja >0,
  na oba k.
  Inace ZAJEDNO/NEODLUCENO/MJESOVITO.
  Sekundarno zasebno: predznak rane razlike
  DR_CON-DR_REL na W67.5/W70 i retencije AUC_REL.
Ograde unaprijed: doprinosi dijele F11 pa nisu
neovisni; permutirani endpointi imaju podove koji
ovise o W (F01/F10 nisu cista nula); C_X(W50)
normalizacija izbor je dizajnera; ConPsi ovdje je
retrieval reprezentanta, ne pravi meki ConPsi;
ista data/CRN; jedna os CORR=4; beam raste s k;
okolina/gramatika/mamci od dizajnera.
"""
import json, os, random, sys
import numpy as np
from multiprocessing import Pool
for _p in ('a5-li7-sufficiency', 'a5-li6-minimal',
           'a5-identity-rc', 'a5-ablation-w675-w85',
           'a5-coverage-scaling', 'a5-q-gate'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_li7_sufficiency as L7
import test_a5_li6_minimal as L6
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
from test_a5_coverage_scaling import gen_data
from test_a5_q_gate import BEAMS

REPS = 200
GRID = ID.GRID
HERE = os.path.dirname(os.path.abspath(__file__))
REPL = {8: {'gen': 196, 'k0': 0.159,
            67.5: (0.872, 172, 141), 75: (0.488, 92, 38),
            85: (0.071, 6, 2),
            'f11': {67.5: (0.846, 167), 75: (0.396, 72)},
            'f01': (0.068, 2), 'f10': (0.416, 57)},
        16: {'gen': 197, 'k0': 0.053,
             67.5: (0.656, 129, 60), 75: (0.156, 26, 1),
             85: (0.032, 0, 0),
             'f11': {67.5: (0.651, 128), 75: (0.116, 18)},
             'f01': (0.036, 0), 'f10': (0.061, 0)}}


def auc_rank(scores, labels):
    """AUC(score -> label True), rang metoda, ties 0.5."""
    order = np.argsort(scores, kind='mergesort')
    s = np.asarray(scores)[order]
    y = np.asarray(labels, dtype=bool)[order]
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return None
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2)
                 / (npos * nneg))


def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    base = L6.Base(k, d, pool, state)
    breps = L7.beam_reps(base)
    beam_idx = sorted(base.beam_set)
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    res = {'generated': generated,
           'K0_cf': float(AB.metrics(base_e, d)['cf'])}

    def seed(tag):
        return 20261500 + 100000 * k + 100 * rep + tag

    rng2 = random.Random(seed(2))
    perm_idx = beam_idx[:]
    rng2.shuffle(perm_idx)
    perm_map = dict(zip(beam_idx, perm_idx))

    cand = []  # (mask_i, expr, seq, is_pool, is_minseq)
    for i in beam_idx:
        items = breps[i]
        minseq_e = items[0][0]
        for e, seq in items:
            cand.append((i, e, seq, False, e == minseq_e))
        cand.append((i, base.pool_expr[i], base.min_seq[i],
                     True, False))
    met_cache = {}
    def met(e):
        v = met_cache.get(e)
        if v is None:
            m = AB.metrics(e, d)
            v = (float(m['cf']), bool(m['equiv']))
            met_cache[e] = v
        return v
    cf = np.array([met(e)[0] for _, e, _, _, _ in cand])
    equiv = np.array([met(e)[1] for _, e, _, _, _ in cand])
    seq = np.array([s for _, _, s, _, _ in cand])
    is_pool = np.array([c[3] for c in cand])
    is_minseq = np.array([c[4] for c in cand])
    minseq_idx = {c[0]: j for j, c in enumerate(cand) if c[4]}
    own = ~is_pool
    perm_allowed = np.zeros(len(cand), dtype=bool)
    for i in beam_idx:
        perm_allowed[minseq_idx[perm_map[i]]] = True

    def pick(score, allowed):
        idx = np.where(allowed)[0]
        return idx[np.lexsort((seq[idx], score[idx]))[0]]

    def record(j):
        return {'cf': float(cf[j]), 'equiv': bool(equiv[j])}

    for w in GRID:
        env = envs[ID.name(w)]
        ee = L7.EnvErr(env)
        errB = np.array([ee.err(e) for _, e, _, _, _ in cand])
        ee_perm = L7.EnvErr(AB.permuted_env(env, seed(1)))
        errBp = np.array([ee_perm.err(e)
                          for _, e, _, _, _ in cand])
        f11 = pick(errB / 2, own)
        f10 = pick(errB / 2, perm_allowed)
        f01 = pick(errBp / 2, own)
        f00 = pick(errBp / 2, perm_allowed)
        pool_pick = pick(errB / 2, is_pool)
        own_err = errB[own]; own_eq = equiv[own]
        margin = None
        if own_eq.any() and (~own_eq).any():
            margin = float(own_err[~own_eq].min()
                           - own_err[own_eq].min())
        cell = {'F11': record(f11), 'F10': record(f10),
                'F01': record(f01), 'F00': record(f00),
                'auc_rel': auc_rank(-own_err, own_eq),
                'margin_rel': margin,
                'cov_s0': bool(own_eq.any()),
                'cov_pool': bool(equiv[is_pool].any()),
                'retr_cost': float(cf[pool_pick] - cf[f11])}
        if w in (67.5, 75, 85):
            sel = L6.Selector(base, env)
            best, mem = sel.select(L6.V())
            r = AB.metrics(best[2], d)
            cell['FULL'] = {'cf': float(r['cf']),
                            'equiv': bool(r['equiv']),
                            'Q': len(mem)}
        res[f'W{w}'] = cell
    return res


def crossing(ws, r, level=0.5):
    """W gdje r pada na level; ekstrapolacija ogranicena."""
    ws = np.asarray(ws, dtype=float); r = np.asarray(r)
    if r[0] <= level:
        return float(ws[0]), False
    for a in range(1, len(ws)):
        if r[a] <= level:
            t = (r[a - 1] - level) / (r[a - 1] - r[a])
            return float(ws[a - 1] + t * (ws[a] - ws[a - 1])), False
    slope = (r[-1] - r[-2]) / (ws[-1] - ws[-2])
    if slope >= 0:
        return 95.0, True
    x = ws[-1] + (level - r[-1]) / slope
    return float(min(max(x, ws[-1]), 95.0)), True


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
    # replikacije
    for w in (67.5, 75, 85):
        full = [r[f'W{w}']['FULL'] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in full])), 3),
               sum(x['equiv'] for x in full),
               sum(x['Q'] <= 2 for x in full))
        assert got == REPL[k][w], (w, got)
    for w in (67.5, 75):
        f11 = [r[f'W{w}']['F11'] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in f11])), 3),
               sum(x['equiv'] for x in f11))
        assert got == REPL[k]['f11'][w], (w, got)
    for name, key in (('F01', 'f01'), ('F10', 'f10')):
        rows = [r['W67.5'][name] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               sum(x['equiv'] for x in rows))
        assert got == REPL[k][key], (name, got)
    print('replikacije OK')
    # matrice CF po W
    F = {name: np.array([[r[f'W{w}'][name]['cf'] for r in reps]
                         for w in GRID])
         for name in ('F11', 'F10', 'F01', 'F00')}
    EQ = {name: np.array([sum(r[f'W{w}'][name]['equiv']
                              for r in reps) for w in GRID])
          for name in ('F11', 'F10', 'F01', 'F00')}
    c_rel = (F['F11'] - F['F01']).mean(axis=1)
    c_con = (F['F11'] - F['F10']).mean(axis=1)
    r_rel = c_rel / c_rel[0]; r_con = c_con / c_con[0]
    x_rel, cens_rel = crossing(GRID, r_rel)
    x_con, cens_con = crossing(GRID, r_con)
    # bootstrap
    rng = np.random.default_rng(20262200 + k)
    B = 10000
    idx = rng.integers(0, REPS, size=(B, REPS))
    def boot_curves():
        cr = np.empty((B, len(GRID))); cc = np.empty_like(cr)
        for wi in range(len(GRID)):
            cr[:, wi] = (F['F11'][wi] - F['F01'][wi])[idx].mean(axis=1)
            cc[:, wi] = (F['F11'][wi] - F['F10'][wi])[idx].mean(axis=1)
        return cr / cr[:, [0]], cc / cc[:, [0]]
    br, bc = boot_curves()
    bx_rel = np.array([crossing(GRID, br[b])[0] for b in range(B)])
    bx_con = np.array([crossing(GRID, bc[b])[0] for b in range(B)])
    diff = bx_con - bx_rel
    diff_ci = [float(np.percentile(diff, 2.5)),
               float(np.percentile(diff, 97.5))]
    diff_p = float(2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
    i675 = GRID.index(67.5); i70 = GRID.index(70)
    early = {}
    for lab, wi in (('W67.5', i675), ('W70', i70)):
        d_b = (1 - bc[:, wi]) - (1 - br[:, wi])
        early[lab] = {
            'dr_rel': float(1 - r_rel[wi]),
            'dr_con': float(1 - r_con[wi]),
            'diff': float((1 - r_con[wi]) - (1 - r_rel[wi])),
            'ci': [float(np.percentile(d_b, 2.5)),
                   float(np.percentile(d_b, 97.5))],
            'p': float(2 * min(np.mean(d_b <= 0),
                               np.mean(d_b >= 0)))}
    # sekundarno
    auc_w, auc_n, marg_w, cov_w, retr_w = [], [], [], [], []
    for w in GRID:
        aucs = [r[f'W{w}']['auc_rel'] for r in reps
                if r[f'W{w}']['auc_rel'] is not None]
        margs = [r[f'W{w}']['margin_rel'] for r in reps
                 if r[f'W{w}']['margin_rel'] is not None]
        auc_w.append(float(np.mean(aucs)) if aucs else None)
        auc_n.append(len(aucs))
        marg_w.append(float(np.mean(margs)) if margs else None)
        cov_w.append(float(np.mean([r[f'W{w}']['cov_s0']
                                    for r in reps])))
        retr_w.append(float(np.mean([r[f'W{w}']['retr_cost']
                                     for r in reps])))
    print('W      F11    F10    F01    F00   C_REL  C_CON  '
          'R_REL  R_CON  AUC_REL MARGIN RETR')
    for wi, w in enumerate(GRID):
        print(f"{w:<6} {F['F11'][wi].mean():.3f}  "
              f"{F['F10'][wi].mean():.3f}  {F['F01'][wi].mean():.3f}  "
              f"{F['F00'][wi].mean():.3f}  {c_rel[wi]:+.3f} "
              f"{c_con[wi]:+.3f}  {r_rel[wi]:.3f}  {r_con[wi]:.3f}  "
              f"{auc_w[wi] if auc_w[wi] is None else round(auc_w[wi],3)}  "
              f"{marg_w[wi] if marg_w[wi] is None else round(marg_w[wi],3)}  "
              f"{retr_w[wi]:+.3f}  ekviv11 {EQ['F11'][wi]}")
    print(f"W50x REL {x_rel:.2f} (cenz {cens_rel}) CON "
          f"{x_con:.2f} (cenz {cens_con}) razlika CON-REL "
          f"{x_con - x_rel:+.2f} CI[{diff_ci[0]:+.2f},"
          f"{diff_ci[1]:+.2f}] p {diff_p:.4f}")
    for lab, e in early.items():
        print(f"rani {lab}: DR_REL {e['dr_rel']:.3f} DR_CON "
              f"{e['dr_con']:.3f} razlika {e['diff']:+.3f} "
              f"CI[{e['ci'][0]:+.3f},{e['ci'][1]:+.3f}] "
              f"p {e['p']:.4f}")
    return {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
            'grid': GRID,
            'cf': {n: F[n].mean(axis=1).tolist() for n in F},
            'equiv_n': {n: EQ[n].tolist() for n in EQ},
            'c_rel': c_rel.tolist(), 'c_con': c_con.tolist(),
            'r_rel': r_rel.tolist(), 'r_con': r_con.tolist(),
            'dr_rel': (1 - r_rel).tolist(),
            'dr_con': (1 - r_con).tolist(),
            'x_rel': x_rel, 'x_con': x_con,
            'cens_rel': cens_rel, 'cens_con': cens_con,
            'diff': float(x_con - x_rel), 'diff_ci': diff_ci,
            'diff_p': diff_p, 'early': early,
            'auc_rel': auc_w, 'auc_n': auc_n,
            'margin_rel': marg_w, 'cov_s0': cov_w,
            'retr_cost': retr_w}


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('LI-14 drift razdvajanje, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon'
          + (' [QUICK 2]' if quick else ''), flush=True)
    results = {}
    for k in ks:
        data = gen_data(k)
        envs = ID.gen_envs_grid(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep]) for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'],
                      {w: (round(r[f'W{w}']['F11']['cf'], 3),
                           round(r[f'W{w}']['F10']['cf'], 3),
                           round(r[f'W{w}']['F01']['cf'], 3))
                       for w in (50, 67.5, 85)})
            continue
        cache = f'{HERE}/cache_li14_k{k}.json'
        reps = json.load(open(cache)) if os.path.exists(cache) else []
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
        fam.append(max(results[k]['diff_p'], 1 / 10000))
        labels.append(f'k{k}_crossing')
        fam.append(max(results[k]['early']['W67.5']['p'],
                       1 / 10000))
        labels.append(f'k{k}_early675')
    adj = holm(fam)
    print('\n=== Holm primarna obitelj (4) ===')
    for lab, p, a in zip(labels, fam, adj):
        print(f'{lab}: p={p:.4f} Holm={a:.4f}')
    crit = {}
    for k in (8, 16):
        r = results[k]
        crit[k] = {
            'diff': r['diff'], 'diff_ci': r['diff_ci'],
            'con_first': bool(r['diff'] <= -2.5
                              and r['diff_ci'][1] < 0),
            'rel_first': bool(r['diff'] >= 2.5
                              and r['diff_ci'][0] > 0),
            'early_diff_675': r['early']['W67.5']['diff'],
            'early_diff_70': r['early']['W70']['diff']}
        print(f"k={k} kriteriji {crit[k]}")
    if all(crit[k]['con_first'] for k in (8, 16)):
        verdict = ('LI-14 CON PRVI (P3): retrieval drift '
                   'prije organizacijskog na oba k')
    elif all(crit[k]['rel_first'] for k in (8, 16)):
        verdict = ('LI-14 REL PRVI: organizacijski drift '
                   'prije retrieval drifta na oba k')
    else:
        verdict = ('LI-14 ZAJEDNO/NEODLUCENO/MJESOVITO: '
                   'kriterij razdvajanja ne na oba k')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)
    json.dump({'results': results,
               'holm': dict(zip(labels, adj)),
               'criteria': {str(k): v for k, v in crit.items()},
               'verdict': verdict},
              open(f'{HERE}/rezultati_li14_drift.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
