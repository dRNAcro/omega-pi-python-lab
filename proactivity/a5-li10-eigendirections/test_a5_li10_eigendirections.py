#!/usr/bin/env python3
"""
LI-10 eigensmjerovi stabilnosti - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15. Copilot AR125: LI-9 odbacio
ostar minimum i ravan manifold; S0=REL_B+ConPsi na
anizotropnoj padini, meki i tvrdi stupnjevi slobode.
LI-10 pitanje: u kojim se smjerovima jezgra smije
deformirati - smjerovi sporog pada (meki), brzog
kolapsa (kruti), postoji li dominantan krut mod
vezan uz ConPsi?
Operacionalizacija zakljucana PRIJE pokretanja
(protokol nije definirao aparatne detalje):
  Aparat/CRN isti kao LI-3..LI-9: 200 ponavljanja po k,
  k=8 BEAM=128 / k=16 BEAM=512, CORR=4, search stvarno
  ponovno izveden po ponavljanju. Primarno W67.5,
  sekundarno W75. Ista data/CRN, nije svjeza potvrda.
  S0 = argmin errB/2 medju beam maskama, vodja =
  min-errB min-size reprezentant (= LI-7 S0_STRICT).
  Lokalni parametarski prostor theta=(a,b,c,d),
  standardizirane jedinice iz LI-9 ljestvica, score
  maske i: s_i(theta) = s0_i + a*0.05*errA_i
    + b*0.01*(sz_min_i-7) + c*(errB64_i/2 - s0_i)
    + d*0.01*(nvar_i-4)
  gdje je a=REL (REL_A primjesa, a=1 <=> lambda 0.05),
  b=CON (ConPsi size penalty po cvoru izraza, b=1 <=>
  gamma 0.01; sz medijan beam maski 7), c=SUB
  (preciznost REL_B uzorka, c=1 <=> errB na 64/80
  bitova), d=VAR (forma: broj razlicitih varijabli
  vodje, d=1 <=> 0.01 po varijabli). REL<->ConPsi
  odnos ulazi kao krizni clan a*b kvadratnog fita.
  Dizajn: centar + aksijalno +-1,+-2 po osi (16) +
  faktorijalno +-1 sve kombinacije (16) = 33 tocke;
  odziv CF(theta) po ponavljanju (argmin scorea,
  tie seq). Kvadratni fit srednjeg CF(theta):
  gradijent g i Hessian H_CF; matrica zakrivljenosti
  gubitka L = -H_CF, eigensustav lambda_1>=...>=lambda_4,
  svojstveni vektori v_j (optereceja po osima).
  Bootstrap 10000 preko ponavljanja (upareno) za
  lambda, |optereceja| i omjere. Split-half validacija:
  eigensmjerovi iz parnih/neparnih 100 ponavljanja,
  sonda na zadrzanoj polovici: pad CF u theta=
  +-t*v_j, t=1,2 (prosjek predznaka), za kruti
  (v_1) i meki (v_4) smjer te ciste osi.
  Metrike: CF, ekviv, TR prema FULL, I_vodja u centru
  i aksijalnim tockama; gradijent (padina), Hessian,
  lambda, v, anizotropija lambda_max/median|lambda|,
  efektivna dimenzija (participation ratio |lambda|).
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 0.872/172/141 i 0.656/129/60,
  W75 0.488/92/38 i 0.156/26/1; S0 W67.5 0.846/167
  i 0.651/128, W75 0.396/72 i 0.116/18; K0
  0.159/0.053.
  Anizotropija: lambda_max > 0 i lambda_max /
  median(|lambda|) >= 2 na oba k, bootstrap
  P(omjer>=2) >= 0.95 na oba k.
  Meki smjer: lambda_min <= 0.25*lambda_max na oba k
  (negativna lambda_min = CF zakrivljen prema gore,
  smjer uspona/padine, broji se kao mek).
  Dominantan krut ConPsi mod: |v_1[CON]| >= 0.60
  na oba k.
  Split-half: zadrzana polovica, pad CF pri t=2
  kruti smjer >= 2x pad mekog smjera i >= 0.02,
  u >= 3/4 kombinacija (fold x k).
  Presuda: EIGENSTRUKTURA POTVRDJENA ako anizotropija
  + meki smjer + split-half; uz to ConPsi mod zasebno
  DA/NE. Djelomicno ako tocno dva od tri; inace
  NIJE PODRZANA (lokalna geometrija ~izotropna ili
  eigensmjerovi ne generaliziraju).
Ograde unaprijed: perturbacije selekcijske, ne
generacijske; osi i standardizacija izbori dizajnera
(eigensmjerovi ovise o metrichi parametarskog
prostora); kvadratni fit lokalna aproksimacija
stepenastog odziva, theta do +-2; CON os je size
penalty medju maskama (unutar maske svi reprezentanti
min-size, pravi meki ConPsi i dalje netestiran);
ista data/CRN; jedna os CORR=4; beam raste s k.
"""
import itertools, json, os, sys
import numpy as np
from multiprocessing import Pool
for _p in ('a5-li9-stability', 'a5-li7-sufficiency',
           'a5-li6-minimal', 'a5-identity-rc',
           'a5-ablation-w675-w85', 'a5-coverage-scaling',
           'a5-q-gate'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_li9_stability as L9
import test_a5_li7_sufficiency as L7
import test_a5_li6_minimal as L6
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
from test_a5_coverage_scaling import gen_data
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
AXES = ['REL', 'CON', 'SUB', 'VAR']
REPL = L6.REPL
S0_REPL = L9.S0_REPL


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
    bm = AB.metrics(base_e, d)
    res = {'generated': generated,
           'K0_cf': float(bm['cf'])}
    for w in (67.5, 75):
        env = envs[ID.name(w)]
        ee = L7.EnvErr(env)
        ee64 = L7.EnvErr(L9.sub_env(env, 64))
        sel = L6.Selector(base, env)
        best, mem = sel.select(L6.V())
        r = AB.metrics(best[2], d)
        res[f'W{w}_FULL'] = {
            'cf': float(r['cf']), 'equiv': bool(r['equiv']),
            'Q': len(mem)}
        rows = []
        for i in beam_idx:
            e, seq = min(breps[i],
                         key=lambda t: (ee.err(t[0]), t[1]))
            met = AB.metrics(e, d)
            s0 = ee.err(e) / 2
            rows.append({
                's0': float(s0),
                'seq': int(seq),
                'F': [float(0.05 * base.errA[i]),
                      float(0.01 * (base.sz_min[i] - 7)),
                      float(ee64.err(e) / 2 - s0),
                      float(0.01 * (bin(base.varmask(e))
                                    .count('1') - 4))],
                'cf': float(met['cf']),
                'equiv': bool(met['equiv']),
                'I_leader': bool(e == ref_leader),
                'leader_errb': float(ee.err(e)),
            })
        res[f'W{w}_rows'] = rows
    return res


def design_points():
    pts = [np.zeros(4)]
    for j in range(4):
        for t in (-2, -1, 1, 2):
            p = np.zeros(4); p[j] = t; pts.append(p)
    for signs in itertools.product((-1, 1), repeat=4):
        pts.append(np.array(signs, dtype=float))
    return pts


def quad_design(pts):
    rows = []
    for p in pts:
        row = [1.0] + list(p) + [p[j] ** 2 for j in range(4)]
        row += [p[a] * p[b] for a in range(4)
                for b in range(a + 1, 4)]
        rows.append(row)
    return np.array(rows)


def fit_quad(cf_mean, pinv):
    beta = pinv @ cf_mean
    g = beta[1:5]
    H = np.zeros((4, 4))
    for j in range(4):
        H[j, j] = 2 * beta[5 + j]
    idx = 9
    for a in range(4):
        for b in range(a + 1, 4):
            H[a, b] = H[b, a] = beta[idx]; idx += 1
    return beta[0], g, H


def eval_theta(rows_list, theta):
    """CF/ekviv/I po ponavljanju za jedan theta."""
    out = []
    for rows in rows_list:
        s0 = np.array([r['s0'] for r in rows])
        F = np.array([r['F'] for r in rows])
        seq = np.array([r['seq'] for r in rows])
        score = s0 + F @ theta
        i = int(np.lexsort((seq, score))[0])
        out.append(rows[i])
    return out


def cf_matrix(rows_list, pts):
    return np.array([[eval_theta([rows], p)[0]['cf']
                      for p in pts] for rows in rows_list])


def eigen_of(cf_mean, pinv):
    c0, g, H = fit_quad(cf_mean, pinv)
    L = -H
    lam, V = np.linalg.eigh(L)          # uzlazno
    order = np.argsort(lam)[::-1]
    return c0, g, H, lam[order], V[:, order]


def analyze(k, reps, pts, pinv):
    gen = sum(r['generated'] for r in reps)
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated "
          f"{gen}/{REPL[k]['gen']} ===")
    assert gen == REPL[k]['gen']
    k0 = np.array([r['K0_cf'] for r in reps])
    print(f"K0 CF {k0.mean():.3f}/{REPL[k]['k0']}")
    assert round(float(k0.mean()), 3) == REPL[k]['k0']
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'cells': {}}
    for w in (67.5, 75):
        full = [r[f'W{w}_FULL'] for r in reps]
        cf = float(np.mean([x['cf'] for x in full]))
        eq = sum(x['equiv'] for x in full)
        acc = sum(x['Q'] <= 2 for x in full)
        exp = REPL[k][w]
        ok = (round(cf, 3), eq, acc) == exp
        print(f"Replikacija W{w} FULL CF {cf:.3f}/{exp[0]} "
              f"ekviv {eq}/{exp[1]} accept {acc}/{exp[2]} "
              f"-> {'OK' if ok else 'ODSTUPANJE'}")
        assert ok
        rows_list = [r[f'W{w}_rows'] for r in reps]
        center = eval_theta(rows_list, np.zeros(4))
        s0cf = float(np.mean([x['cf'] for x in center]))
        s0eq = sum(x['equiv'] for x in center)
        exp0 = S0_REPL[k][w]
        ok0 = (round(s0cf, 3), s0eq) == exp0
        print(f"Replikacija W{w} S0 CF {s0cf:.3f}/{exp0[0]} "
              f"ekviv {s0eq}/{exp0[1]} -> "
              f"{'OK' if ok0 else 'ODSTUPANJE'}")
        assert ok0
        den = np.array([x['cf'] for x in full]) - k0
        CM = cf_matrix(rows_list, pts)      # 200 x 33
        cf_mean = CM.mean(axis=0)
        c0, g, H, lam, V = eigen_of(cf_mean, pinv)
        # bootstrap preko ponavljanja
        rng = np.random.default_rng(20261800 + k +
                                    (0 if w == 67.5 else 7))
        B = 10000
        idx = rng.integers(0, REPS, size=(B, REPS))
        means = CM[idx].mean(axis=1)        # B x 33
        betas = means @ pinv.T              # B x 15
        lam_b = np.empty((B, 4)); load_b = np.empty((B, 4, 4))
        g_b = betas[:, 1:5]
        for bi in range(B):
            Hb = np.zeros((4, 4))
            for j in range(4):
                Hb[j, j] = 2 * betas[bi, 5 + j]
            ii = 9
            for a in range(4):
                for b in range(a + 1, 4):
                    Hb[a, b] = Hb[b, a] = betas[bi, ii]; ii += 1
            lb, Vb = np.linalg.eigh(-Hb)
            o = np.argsort(lb)[::-1]
            lam_b[bi] = lb[o]
            load_b[bi] = np.abs(Vb[:, o]).T   # [mode, axis]
        ratio = lam[0] / np.median(np.abs(lam))
        ratio_b = lam_b[:, 0] / np.median(np.abs(lam_b), axis=1)
        p_ratio = float(np.mean(ratio_b >= 2))
        eff_dim = float((np.abs(lam).sum() ** 2) /
                        (np.abs(lam) ** 2).sum())
        # aksijalni profili i TR
        axial = {}
        for j, ax in enumerate(AXES):
            prof = {}
            for t in (-2, -1, 1, 2):
                p = np.zeros(4); p[j] = t
                sel = eval_theta(rows_list, p)
                cfs = np.array([x['cf'] for x in sel])
                prof[str(t)] = {
                    'cf': float(cfs.mean()),
                    'equiv_n': int(sum(x['equiv'] for x in sel)),
                    'tr': float((cfs - k0).mean() / den.mean())}
            axial[ax] = prof
            print(f"W{w} os {ax}: " + " ".join(
                f"t={t} CF {prof[str(t)]['cf']:.3f} "
                f"TR {prof[str(t)]['tr']:.3f}"
                for t in (-2, -1, 1, 2)))
        print(f"W{w} gradijent g (CF po jedinici): "
              f"{dict(zip(AXES, np.round(g, 4)))}")
        print(f"W{w} Hessian H_CF dijagonala: "
              f"{np.round(np.diag(H), 4)} krizni RELxCON "
              f"{H[0,1]:.4f}")
        print(f"W{w} lambda (gubitak): {np.round(lam, 4)} "
              f"omjer {ratio:.2f} P(>=2) {p_ratio:.3f} "
              f"eff_dim {eff_dim:.2f}")
        for m in range(4):
            print(f"W{w} mod{m+1} lambda {lam[m]:.4f} "
                  f"CI[{np.percentile(lam_b[:,m],2.5):.4f},"
                  f"{np.percentile(lam_b[:,m],97.5):.4f}] "
                  f"v {dict(zip(AXES, np.round(V[:,m],3)))}")
        # split-half sonda
        folds = []
        for fold in (0, 1):
            tr_idx = [i for i in range(REPS) if i % 2 == fold]
            te_idx = [i for i in range(REPS) if i % 2 != fold]
            _, _, _, lam_tr, V_tr = eigen_of(
                CM[tr_idx].mean(axis=0), pinv)
            te_rows = [rows_list[i] for i in te_idx]
            base_cf = float(np.mean(
                [x['cf'] for x in eval_theta(te_rows,
                                             np.zeros(4))]))
            drops = {}
            for name, vec in (('rigid', V_tr[:, 0]),
                              ('soft', V_tr[:, 3]),
                              *[(f'axis_{ax}',
                                 np.eye(4)[j])
                                for j, ax in enumerate(AXES)]):
                for t in (1, 2):
                    cfs = []
                    for sgn in (1, -1):
                        sel = eval_theta(te_rows, sgn * t * vec)
                        cfs.append(np.mean([x['cf']
                                            for x in sel]))
                    drops[f'{name}_t{t}'] = float(
                        base_cf - np.mean(cfs))
            folds.append({'fold': fold,
                          'lam_train': lam_tr.tolist(),
                          'v_rigid': V_tr[:, 0].tolist(),
                          'v_soft': V_tr[:, 3].tolist(),
                          'base_cf_test': base_cf,
                          'drops': drops})
            print(f"W{w} fold{fold} lam_tr "
                  f"{np.round(lam_tr,4)} padovi t2 kruti "
                  f"{drops['rigid_t2']:.3f} meki "
                  f"{drops['soft_t2']:.3f} osi " +
                  " ".join(f"{ax} {drops[f'axis_{ax}_t2']:.3f}"
                           for ax in AXES))
        out['cells'][str(w)] = {
            'full_cf': cf, 's0_cf': s0cf, 's0_equiv': s0eq,
            's0_tr': float((np.array([x['cf'] for x in center])
                            - k0).mean() / den.mean()),
            'gradient': g.tolist(), 'hessian': H.tolist(),
            'lambda': lam.tolist(),
            'lambda_ci': [[float(np.percentile(lam_b[:, m], 2.5)),
                           float(np.percentile(lam_b[:, m], 97.5))]
                          for m in range(4)],
            'eigenvectors': V.T.tolist(),   # [mode][axis]
            'loadings_abs_ci': [
                [[float(np.percentile(load_b[:, m, j], 2.5)),
                  float(np.percentile(load_b[:, m, j], 97.5))]
                 for j in range(4)] for m in range(4)],
            'anisotropy_ratio': float(ratio),
            'p_ratio_ge2': p_ratio,
            'eff_dim': eff_dim,
            'gradient_ci': [[float(np.percentile(g_b[:, j], 2.5)),
                             float(np.percentile(g_b[:, j], 97.5))]
                            for j in range(4)],
            'axial': axial, 'folds': folds,
            'design_cf_mean': cf_mean.tolist(),
        }
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('LI-10 eigensmjerovi stabilnosti, 200 '
          'ponavljanja po k, kriteriji prije pokretanja, '
          'prijedlog nije kanon'
          + (' [QUICK 2]' if quick else ''), flush=True)
    pts = design_points()
    pinv = np.linalg.pinv(quad_design(pts))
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
                      len(r['W67.5_rows']),
                      r['W67.5_rows'][0])
            continue
        cache = f'{HERE}/cache_li10_k{k}.json'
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
        results[k] = analyze(k, reps, pts, pinv)
    if quick:
        return
    # presuda na primarnoj celiji W67.5
    aniso = all(results[k]['cells']['67.5']['lambda'][0] > 0
                and results[k]['cells']['67.5']
                ['anisotropy_ratio'] >= 2
                and results[k]['cells']['67.5']
                ['p_ratio_ge2'] >= 0.95 for k in (8, 16))
    soft = all(results[k]['cells']['67.5']['lambda'][3]
               <= 0.25 * results[k]['cells']['67.5']
               ['lambda'][0] for k in (8, 16))
    conpsi = all(abs(results[k]['cells']['67.5']
                     ['eigenvectors'][0][1]) >= 0.60
                 for k in (8, 16))
    fold_ok = 0
    for k in (8, 16):
        for f in results[k]['cells']['67.5']['folds']:
            d = f['drops']
            if d['rigid_t2'] >= 2 * d['soft_t2'] \
                    and d['rigid_t2'] >= 0.02:
                fold_ok += 1
    split = fold_ok >= 3
    n_pass = sum([aniso, soft, split])
    if n_pass == 3:
        verdict = ('LI-10 EIGENSTRUKTURA POTVRDJENA: '
                   'anizotropija + meki smjer + split-half '
                   'generalizacija krutog smjera')
    elif n_pass == 2:
        verdict = 'LI-10 DJELOMICNO: tocno dva od tri kriterija'
    else:
        verdict = ('LI-10 NIJE PODRZANA: lokalna geometrija '
                   '~izotropna ili eigensmjerovi ne '
                   'generaliziraju')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(f'Anizotropija: {aniso}; meki smjer: {soft}; '
          f'split-half: {split} ({fold_ok}/4); '
          f'dominantan krut ConPsi mod: {conpsi}')
    print(verdict)
    json.dump({'results': results, 'aniso': aniso,
               'soft': soft, 'split_half': split,
               'fold_ok': fold_ok, 'conpsi_rigid': conpsi,
               'verdict': verdict},
              open(f'{HERE}/rezultati_li10_eigendirections.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
