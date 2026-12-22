#!/usr/bin/env python3
"""
LI-9 stabilnost minimalne jezgre - STVARNO, PRIJEDLOG,
nije kanon. 2026-12-15. Copilot AR124: LI-8 nije
potvrdio operator, S0=REL_B+ConPsi stabilna je
minimalna konfiguracija. LI-9 pitanje: je li S0
jedinstven (ostar) minimum, plato ili manifold /
klasa ekvivalentnih jezgri? Perturbacije oko S0:
S0 +/- eps REL_B, S0 +/- eps ConPsi; mjere CF/TR/I/AUC
(QS nema smisla za S0 bez kvoruma; AUC(-errB vodje)
je diskriminacijski analog, Q se ne racuna).
Operacionalizacija zakljucana PRIJE pokretanja
(protokol nije definirao eps ni aparatne detalje):
  Aparat/CRN isti kao LI-3..LI-8: 200 ponavljanja po k,
  k=8 BEAM=128 / k=16 BEAM=512, CORR=4, search stvarno
  ponovno izveden po ponavljanju. Primarno W67.5,
  sekundarno W75 (podskup), W50 FULL referenca za
  I_vodja. Ista data/CRN, nije svjeza potvrda.
  S0 = argmin errB/2 medju beam maskama, vodja =
  min-errB min-size reprezentant izabrane maske
  (= LI-7 S0_STRICT / LI-8 S0_REF, replikacija).
  Mask-level tablica: s0_i = errB(con rep_i)/2.
  Osi perturbacija (sve selekcija, generator fiksan):
   RELmix lambda: score = s0 + lambda*errA(maske),
     lambda u {-0.25,-0.1,-0.05,-0.02,0.02,0.05,0.1,
     0.25,0.5}; + = REL_A primjesa (relativno slabiji
     REL_B), - = anti-train. lambda=0.5 je LI-7
     S0_RELA (poznato TR>1).
   NOISE sigma: score = s0 + sigma*z_i, z_i standardni
     normalni CRN po maski (isti z skaliran svim
     sigma, pathwise), sigma u {0.0025,0.005,0.01,
     0.02,0.04} (jedinica scorea; errB korak/2 =
     0.00625). Jedan draw po ponavljanju.
   SUB_m: score = errB_m(con rep)/2 na prvih m bitova
     okoline, m u {72,64,56,48,40} od 80 (slabiji
     REL_B uzorak, ConPsi fiksan).
   GAMMA g (meki ConPsi): kandidati po maski con rep
     (score s0) i pool rep (score errB(pool)/2 +
     g*(pool_size-sz_min)); g u {0.04,0.02,0.01,0.005,
     0.0025,0,-0.005,-0.01,-0.02}; g->inf je S0
     (leksikografski min-size), g=0 bez size kazne
     medju dvije klase reprezentanta, g<0 anti-size.
     Ograda: samo dvije klase reprezentanta, ne svi.
   DROP_p: svaka beam maska nedostupna s vjerojatnoscu
     p (CRN uniform, nested), p u {0.05,0.1,0.25,0.5}
     (nepotpun ConPsi retrieval).
   EXP_f: kandidati beam + sljedecih maski po pool
     scoreu do f*BEAM, f u {1.25,1.5,2} (prosiren
     ConPsi/arhiva, S0 selekcija).
   EPSQ_eps: medju maskama s0 <= min+eps, eps u
     {0.00625,0.0125,0.025}, sekundarni izbor min errA
     (_A), min sz_min (_SZ), slucajan CRN (_R).
   SOFT_tau: argmin s0 + tau*g_i, g_i Gumbel CRN
     (softmin uzorkovanje), tau u {0.0025,0.005,0.01,
     0.02}.
  Margine po celiji: margin2 = drugi - najbolji s0;
  margin_equiv = najbolji neekviv s0 - ekviv s0
  (ekviv maska = clean, ako je u beamu); broj maski
  unutar eps od minimuma; rang ekviv maske po s0.
  Metrike: CF, ekviv, TR prema FULL, I_vodja,
  AUC(-errB vodje -> ekviv), udio istog vodje/maske
  kao S0, uparene CF razlike prema S0, bootstrap CI
  10000, Holm primarna obitelj 8 perturbacija x 2 k
  (RM_-0.05, RM_+0.05, NOISE_0.01, SUB_64, GAM_0.01,
  GAM_-0.01, DROP_0.1, EXP_1.5; W67.5).
KRITERIJI (prije pokretanja):
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 0.872/172/141 i 0.656/129/60,
  W75 0.488/92/38 i 0.156/26/1; S0 W67.5 0.846/167
  i 0.651/128, W75 0.396/72 i 0.116/18; K0
  0.159/0.053.
  Os PLATO: najmanja perturbacija osi zadrzava
  TR>=0.90 na oba k (W67.5). Najmanje: RM+ 0.02,
  RM- -0.02, NOISE 0.0025, SUB 72, GAM+ 0.04,
  GAM- -0.005, DROP 0.05, EXP 1.25, SOFT 0.0025,
  EPSQ_A 0.00625.
  Os OSTRA: najmanja perturbacija TR<0.50 ili pad
  CF prema S0 >=0.10 na barem jednom k.
  Klasa ekvivalentnih jezgri: varijanta (ne S0) s
  TR>=0.90 na oba k i istim vodjom kao S0 u <=75%
  ponavljanja na oba k.
  Presuda: PLATO/MANIFOLD ako >=7/10 osi plato i
  klasa neprazna; OSTAR MINIMUM ako >=7/10 osi
  ostre; inace ANIZOTROPNA stabilnost (plato u
  nekim smjerovima, ostra u drugima) s popisom osi.
Ograde unaprijed: perturbacije su selekcijske, ne
generacijske; lambda/gamma/sigma ljestvice izbori
dizajnera; jedan noise/Gumbel/drop draw po
ponavljanju (CRN nested); SUB bitovi fiksni podskup;
EXP poredak po pool scoreu (train kontekst); ista
data/CRN; jedna os CORR=4; beam raste s k.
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
LAMBDAS = [-0.25, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1,
           0.25, 0.5]
SIGMAS = [0.0025, 0.005, 0.01, 0.02, 0.04]
SUBS = [72, 64, 56, 48, 40]
GAMMAS = [0.04, 0.02, 0.01, 0.005, 0.0025, 0.0,
          -0.005, -0.01, -0.02]
DROPS = [0.05, 0.1, 0.25, 0.5]
EXPS = [1.25, 1.5, 2.0]
EPSQS = [0.00625, 0.0125, 0.025]
TAUS = [0.0025, 0.005, 0.01, 0.02]


def nm(prefix, v):
    return f'{prefix}_{v:g}'


ALL_VARS = (['S0'] + [nm('RM', v) for v in LAMBDAS] +
            [nm('NOISE', v) for v in SIGMAS] +
            [nm('SUB', v) for v in SUBS] +
            [nm('GAM', v) for v in GAMMAS] +
            [nm('DROP', v) for v in DROPS] +
            [nm('EXP', v) for v in EXPS] +
            [nm(f'EPSQ_{t}', v) for v in EPSQS
             for t in ('A', 'SZ', 'R')] +
            [nm('SOFT', v) for v in TAUS])
SECONDARY = ['S0', 'RM_-0.05', 'RM_0.05', 'RM_0.5',
             'NOISE_0.01', 'SUB_64', 'GAM_0.01',
             'GAM_-0.01', 'GAM_0', 'DROP_0.1',
             'EXP_1.5', 'EPSQ_A_0.0125']
PRIMARY_DIFFS = ['RM_-0.05', 'RM_0.05', 'NOISE_0.01',
                 'SUB_64', 'GAM_0.01', 'GAM_-0.01',
                 'DROP_0.1', 'EXP_1.5']
AXES = {'RM+': 'RM_0.02', 'RM-': 'RM_-0.02',
        'NOISE': 'NOISE_0.0025', 'SUB': 'SUB_72',
        'GAM+': 'GAM_0.04', 'GAM-': 'GAM_-0.005',
        'DROP': 'DROP_0.05', 'EXP': 'EXP_1.25',
        'SOFT': 'SOFT_0.0025',
        'EPSQ_A': 'EPSQ_A_0.00625'}


def sub_env(env, m):
    lit, ym, full, n = env
    hm = (1 << m) - 1
    return ([l & hm for l in lit], ym & hm, hm, m)


def record(e, mask_i, d, ref_leader, base, ee, s0_e, s0_i):
    met = AB.metrics(e, d)
    return {'cf': float(met['cf']),
            'equiv': bool(met['equiv']),
            'size': int(base.expr_sz(e)),
            'I_leader': bool(e == ref_leader),
            'leader_errb': float(ee.err(e)),
            'same_leader': bool(e == s0_e),
            'same_mask': bool(mask_i == s0_i)}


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
           'K0': {'cf': float(bm['cf']),
                  'equiv': bool(bm['equiv'])}}
    # poredak maski po pool scoreu za EXP
    pool_order = [int(i) for i in
                  np.argsort(base.pool_score, kind='stable')]
    for w, varnames in ((67.5, ALL_VARS), (75, SECONDARY)):
        env = envs[ID.name(w)]
        ee = L7.EnvErr(env)
        sel = L6.Selector(base, env)
        best, mem = sel.select(L6.V())
        r = AB.metrics(best[2], d)
        res[f'W{w}_FULL'] = {
            'cf': float(r['cf']), 'equiv': bool(r['equiv']),
            'Q': len(mem),
            'I_leader': bool(best[2] == ref_leader),
            'size': int(base.expr_sz(best[2]))}
        # mask-level tablica beam maski
        con = {}   # i -> (s0, seq, expr)
        for i in beam_idx:
            e, seq = min(breps[i],
                         key=lambda t: (ee.err(t[0]), t[1]))
            con[i] = (ee.err(e) / 2, seq, e)
        s0_i = min(beam_idx, key=lambda i: (con[i][0],
                                            con[i][1], i))
        s0_e = con[s0_i][2]
        # CRN perturbacijski drawovi
        rng = np.random.default_rng(
            20261700 + 100000 * k + 100 * rep +
            (0 if w == 67.5 else 1))
        z = {i: float(rng.standard_normal())
             for i in beam_idx}
        u = {i: float(rng.random()) for i in beam_idx}
        u2 = {i: float(rng.random()) for i in beam_idx}
        gumb = {i: -np.log(-np.log(max(u2[i], 1e-12)))
                for i in beam_idx}
        # margine
        srt = sorted(beam_idx,
                     key=lambda i: (con[i][0], con[i][1], i))
        clean_i = None
        for i in beam_idx:
            if base.masks[i] == d['clean']:
                clean_i = i
                break
        marg = {'margin2': float(con[srt[1]][0] -
                                 con[srt[0]][0]),
                'equiv_in_beam': clean_i is not None}
        for eps in EPSQS:
            marg[f'n_eps_{eps:g}'] = int(sum(
                1 for i in beam_idx
                if con[i][0] <= con[s0_i][0] + eps))
        if clean_i is not None:
            noneq = [con[i][0] for i in beam_idx
                     if i != clean_i]
            marg['margin_equiv'] = float(
                min(noneq) - con[clean_i][0])
            marg['rank_equiv'] = int(srt.index(clean_i) + 1)
            marg['s_equiv'] = float(con[clean_i][0])
        else:
            marg['margin_equiv'] = None
            marg['rank_equiv'] = None
            marg['s_equiv'] = None
        marg['s0_score'] = float(con[s0_i][0])
        res[f'W{w}_MARGIN'] = marg

        def put(name, e, i):
            res[f'W{w}_{name}'] = record(
                e, i, d, ref_leader, base, ee, s0_e, s0_i)

        def pick_mask(score):
            return min(beam_idx,
                       key=lambda i: (score(i), con[i][1], i))

        put('S0', s0_e, s0_i)
        for name in varnames:
            if name == 'S0':
                continue
            pre, _, val = name.rpartition('_')
            if name.startswith('EPSQ_'):
                kind = name.split('_')[1]
                eps = float(val)
                cand = [i for i in beam_idx
                        if con[i][0] <= con[s0_i][0] + eps]
                if kind == 'A':
                    i = min(cand, key=lambda i:
                            (base.errA[i], con[i][1], i))
                elif kind == 'SZ':
                    i = min(cand, key=lambda i:
                            (base.sz_min[i], con[i][1], i))
                else:
                    i = min(cand, key=lambda i: (u[i], i))
                put(name, con[i][2], i)
                continue
            v = float(val)
            if pre == 'RM':
                i = pick_mask(lambda i: con[i][0] +
                              v * base.errA[i])
                put(name, con[i][2], i)
            elif pre == 'NOISE':
                i = pick_mask(lambda i: con[i][0] + v * z[i])
                put(name, con[i][2], i)
            elif pre == 'SOFT':
                i = pick_mask(lambda i: con[i][0] +
                              v * gumb[i])
                put(name, con[i][2], i)
            elif pre == 'DROP':
                cand = [i for i in beam_idx if u[i] > v]
                i = min(cand or beam_idx,
                        key=lambda i: (con[i][0], con[i][1], i))
                put(name, con[i][2], i)
            elif pre == 'SUB':
                ee_s = L7.EnvErr(sub_env(env, int(v)))
                i = pick_mask(
                    lambda i: ee_s.err(con[i][2]) / 2)
                put(name, con[i][2], i)
            elif pre == 'GAM':
                best_g = None
                for i in beam_idx:
                    cands = [(con[i][0], con[i][1], con[i][2])]
                    pe = base.pool_expr[i]
                    ps = ee.err(pe) / 2 + v * (
                        base.pool_sz[i] - base.sz_min[i])
                    cands.append((ps, base.min_seq[i], pe))
                    for s, seq, e in cands:
                        if best_g is None or \
                                (s, seq, i) < best_g[:3]:
                            best_g = (s, seq, i, e)
                put(name, best_g[3], best_g[2])
            elif pre == 'EXP':
                n_cand = int(round(v * BEAMS[k]))
                cand_idx = pool_order[:n_cand]
                best_x = None
                for i in cand_idx:
                    if i in con:
                        s, seq, e = con[i]
                    else:
                        items = base.mp[i]
                        e, seq = min(
                            items,
                            key=lambda t: (ee.err(t[0]), t[1]))
                        s = ee.err(e) / 2
                    if best_x is None or \
                            (s, seq, i) < best_x[:3]:
                        best_x = (s, seq, i, e)
                put(name, best_x[3], best_x[2])
            else:
                raise ValueError(name)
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


def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated "
          f"{gen}/{REPL[k]['gen']} ===")
    assert gen == REPL[k]['gen']
    k0 = np.array([r['K0']['cf'] for r in reps])
    print(f"K0 CF {k0.mean():.3f}/{REPL[k]['k0']}")
    assert round(float(k0.mean()), 3) == REPL[k]['k0']
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'cells': {}, 'diffs': {}, 'margins': {}}
    for w, varnames in ((67.5, ALL_VARS), (75, SECONDARY)):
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
        s0rows = [r[f'W{w}_S0'] for r in reps]
        s0cf = float(np.mean([x['cf'] for x in s0rows]))
        s0eq = sum(x['equiv'] for x in s0rows)
        exp0 = S0_REPL[k][w]
        ok0 = (round(s0cf, 3), s0eq) == exp0
        print(f"Replikacija W{w} S0 CF {s0cf:.3f}/"
              f"{exp0[0]} ekviv {s0eq}/{exp0[1]} -> "
              f"{'OK' if ok0 else 'ODSTUPANJE'}")
        assert ok0
        den = np.array([x['cf'] for x in full]) - k0
        cell = {}
        for name in ['FULL'] + varnames:
            rows = [r[f'W{w}_{name}'] for r in reps]
            cfs = np.array([x['cf'] for x in rows])
            dcore = cfs - k0
            labels = [x['equiv'] for x in rows]
            cell[name] = {
                'cf': float(cfs.mean()),
                'equiv_n': int(sum(labels)),
                'size': float(np.mean([x['size']
                                       for x in rows])),
                'I_leader': float(np.mean(
                    [x['I_leader'] for x in rows])),
                'tr': float(dcore.mean() / den.mean()),
                'tr_ci': boot_ratio(dcore, den,
                                    20261730 + k),
                'auc_neg_errb': L6.auc(
                    [-x['leader_errb'] for x in rows], labels)
                if 'leader_errb' in rows[0] else None,
                'same_leader': float(np.mean(
                    [x['same_leader'] for x in rows]))
                if 'same_leader' in rows[0] else None,
                'same_mask': float(np.mean(
                    [x['same_mask'] for x in rows]))
                if 'same_mask' in rows[0] else None,
            }
            c = cell[name]
            print(f"W{w} {name:16s} CF {c['cf']:.3f} ekviv "
                  f"{c['equiv_n']:3d} Ivod {c['I_leader']:.3f} "
                  f"TR {c['tr']:.3f} "
                  f"CI[{c['tr_ci'][0]:.3f},{c['tr_ci'][1]:.3f}] "
                  f"AUCerr {c['auc_neg_errb']} "
                  f"sameL {c['same_leader']}")
        out['cells'][str(w)] = cell
        diffs = {}
        s0cfs = np.array([x['cf'] for x in s0rows])
        for name in varnames:
            if name == 'S0':
                continue
            cfs = np.array([r[f'W{w}_{name}']['cf']
                            for r in reps])
            diff = cfs - s0cfs
            ci, bm = boot_mean_ci(diff, 20261720 + k)
            diffs[name] = {
                'diff_vs_s0': float(diff.mean()), 'ci': ci,
                'p_le0': float((np.sum(bm <= 0) + 1) /
                               (len(bm) + 1)),
                'p_ge0': float((np.sum(bm >= 0) + 1) /
                               (len(bm) + 1))}
            print(f"W{w} diff {name}-S0: {diff.mean():+.3f} "
                  f"CI[{ci[0]:+.3f},{ci[1]:+.3f}]")
        out['diffs'][str(w)] = diffs
        margs = [r[f'W{w}_MARGIN'] for r in reps]
        m2 = np.array([m['margin2'] for m in margs])
        me = np.array([m['margin_equiv'] for m in margs
                       if m['margin_equiv'] is not None],
                      dtype=float)
        rk = [m['rank_equiv'] for m in margs
              if m['rank_equiv'] is not None]
        msum = {
            'margin2_mean': float(m2.mean()),
            'margin2_median': float(np.median(m2)),
            'margin2_q10_q90': [float(np.percentile(m2, 10)),
                                float(np.percentile(m2, 90))],
            'equiv_in_beam_n': int(sum(
                m['equiv_in_beam'] for m in margs)),
            'margin_equiv_mean': float(me.mean())
            if len(me) else None,
            'margin_equiv_median': float(np.median(me))
            if len(me) else None,
            'margin_equiv_pos_n': int(np.sum(me > 0)),
            'rank_equiv_median': float(np.median(rk))
            if rk else None,
            'n_eps_mean': {f'{e:g}': float(np.mean(
                [m[f'n_eps_{e:g}'] for m in margs]))
                for e in EPSQS},
            's0_score_mean': float(np.mean(
                [m['s0_score'] for m in margs])),
        }
        out['margins'][str(w)] = msum
        print(f"W{w} margine: {msum}")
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
    print('LI-9 stabilnost minimalne jezgre, 200 '
          'ponavljanja po k, kriteriji prije pokretanja, '
          'prijedlog nije kanon'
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
                      r['W67.5_S0'], r['W67.5_MARGIN'])
            continue
        cache = f'{HERE}/cache_li9_k{k}.json'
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
    keys = [(k, n) for k in (8, 16) for n in PRIMARY_DIFFS]
    pvals = []
    for k, n in keys:
        d = results[k]['diffs']['67.5'][n]
        pvals.append(min(1.0, 2 * min(d['p_le0'], d['p_ge0'])))
    adj = holm(pvals)
    holm_out = {f'k{k}_{n}': a for (k, n), a in zip(keys, adj)}
    print('\n=== Holm (primarna obitelj 16 razlika) ===')
    for (k, n), pv, a in zip(keys, pvals, adj):
        print(f'k{k} {n}: p={pv:.4f} Holm={a:.4f}')
    axis_plateau, axis_sharp = {}, {}
    for axis, var in AXES.items():
        trs = [results[k]['cells']['67.5'][var]['tr']
               for k in (8, 16)]
        drops = [-results[k]['diffs']['67.5'][var]
                 ['diff_vs_s0'] for k in (8, 16)]
        axis_plateau[axis] = bool(all(t >= 0.90 for t in trs))
        axis_sharp[axis] = bool(any(t < 0.50 for t in trs)
                                or any(dr >= 0.10
                                       for dr in drops))
    eq_class = []
    for var in ALL_VARS:
        if var == 'S0':
            continue
        if all(results[k]['cells']['67.5'][var]['tr'] >= 0.90
               and results[k]['cells']['67.5'][var]
               ['same_leader'] <= 0.75 for k in (8, 16)):
            eq_class.append(var)
    n_plat = sum(axis_plateau.values())
    n_sharp = sum(axis_sharp.values())
    if n_plat >= 7 and eq_class:
        verdict = ('LI-9 PLATO/MANIFOLD: >=7/10 osi plato '
                   'i klasa ekvivalentnih jezgri neprazna')
    elif n_sharp >= 7:
        verdict = ('LI-9 OSTAR MINIMUM: >=7/10 osi ostre '
                   'pri najmanjoj perturbaciji')
    else:
        verdict = ('LI-9 ANIZOTROPNA stabilnost: plato u '
                   'nekim smjerovima, ostra u drugima; '
                   'nije ni cisti plato ni ostar minimum')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(f'Osi plato: {axis_plateau} ({n_plat}/10)')
    print(f'Osi ostre: {axis_sharp} ({n_sharp}/10)')
    print(f'Klasa ekvivalentnih jezgri: {eq_class}')
    print(verdict)
    json.dump({'results': results, 'holm': holm_out,
               'axis_plateau': axis_plateau,
               'axis_sharp': axis_sharp,
               'equiv_class': eq_class, 'verdict': verdict},
              open(f'{HERE}/rezultati_li9_stability.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
