#!/usr/bin/env python3
"""
LI-13 asimetricna nuznost - STVARNO, PRIJEDLOG, nije
kanon. 2026-12-15. Copilot AR128: LI-12 antagonizam,
alternativa B) REL_B = organizacija/nositelj, ConPsi =
most/retrieval sloj. LI-13 pitanje: je li REL_B
primaran - ruse li mali pomaci u REL_B sustav vise od
usporedivih pomaka u ConPsi, uz drugu komponentu
netaknutu/optimalnu?
Operacionalizacija zakljucana PRIJE pokretanja
(protokol nije definirao dozu ni usporedivost):
  Aparat/CRN isti kao LI-3..LI-12: 200 ponavljanja po
  k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4, search
  stvarno ponovno izveden po ponavljanju. Primarno
  W67.5, sekundarno W75. Ista data/CRN, nije svjeza
  potvrda. S0 = LI-7 S0_STRICT: beam maske, svi
  min-size reprezentanti, argmin errB/2, tie seq.
  Doza p = udio komponente zamijenjen randomiziranim
  pandanom (operativna usporedivost, ne ontoloska):
   REL_MIX p: score=((1-p)errB+p*errB_perm)/2, oznake
     druge okoline permutirane (LI-7 K1 seed); p=1=K1.
     ConPsi netaknut.
   CON_PERM p: ugnijezdeni podskup od round(p*N) beam
     maski (fiksni redoslijed seed13) gubi retrieval:
     kandidat te maske = min-seq reprezentant
     permutirane maske (LI-7 K2 mapiranje seed2);
     ostale maske svi min-size reprezentanti; score
     errB/2. p=1=K2 tocno, p=0=S0. REL_B netaknut.
   Doze p = 0,.05,.1,.25,.5,.75,.9,1 (W75 podskup
   0,.1,.25,.5,.75,1).
  Sekundarni modovi (robusnost predznaka):
   REL_SUB q=1-m/80, m=64,48,32,16: errB na prvih m
     bitova (preciznost REL_B, LI-9 SUB).
   CON_POOL p=.2,.4,.6,.8,1: ugnijezdeni podskup maski
     kandidat = pool reprezentant (LI-6 rep='pool')
     umjesto min-size skupa.
   REL_1PERMASK p: REL_MIX ali kandidati samo min-seq
     reprezentant po maski (matched multiplicity prema
     CON endpointu; kontrola winner's curse).
  Kompenzacija (druga strana pojacana) p=.5,1:
   REL_MIX+RELA: +0.5errA; REL_MIX+VAR: +0.01(nvar-4);
   CON_PERM+RELA; CON_PERM+VAR. Rescue =
   (CF_rescue-CF_deg)/(CF_S0-CF_deg).
  Reference pojacanja: S0_RELA, S0_VAR (d=1, svi
  min-size reprezentanti); S0_VAR_MASKREP = tocna
  LI-11 definicija (jedan min-errB reprezentant po
  maski) samo za replikaciju.
  Metrike: CF, ekviv, I_vodja, leader_errB,
  AUC(-leader_errB -> ekviv) po celiji (nedefiniran
  ako jedna klasa), TR=(CF-K0)/(FULL-K0) omjer
  sredina, bootstrap 10000 upareno.
  Asimetrija: AI = AUC_trapz(TR_CON(p)) -
  AUC_trapz(TR_REL(p)) preko p u [0,1]; AI>0 znaci
  REL degradacija boli vise (REL primaran). p50 =
  doza gdje TR pada na 0.5 (linearna interpolacija;
  >1 ako ne padne). Mali-pomak pad TR(0)-TR(.1).
  Holm primarna obitelj: AI, mali-pomak razlika,
  endpoint razlika TR_REL(1)-TR_CON(1), x2 k = 6.
KRITERIJI (prije pokretanja), primarno W67.5:
  Replikacija tocna (odstupanje=stani): generated
  196/197; FULL W67.5 0.872/172/141 i 0.656/129/60,
  W75 0.488/92/38 i 0.156/26/1; K0 0.159/0.053;
  S0 0.846/167 i 0.651/128 (W75 0.396/72,0.116/18);
  REL_MIX1=K1 0.068/2 i 0.036/0; CON_PERM1=K2
  0.416/57 i 0.061/0; S0_RELA 0.904/179 i 0.704/139;
  S0_VAR CF 0.953/0.860.
  REL PRIMARAN (nositelj, ConPsi most): AI>=0.10 i
  CI donja>0 na oba k I p50_REL<p50_CON na oba k.
  CON PRIMARAN: AI<=-0.10 i CI gornja<0 oba k I
  p50_CON<p50_REL oba k.
  SIMETRICNA jezgra: |AI|<0.05 na oba k.
  Inace DJELOMICNA/MIJESANA asimetrija.
  Robusnost zasebno: predznak AI2 (CON_POOL vs
  REL_SUB AUC na [0,.8]) i AI3 (CON_PERM vs
  REL_1PERMASK) jednak predznaku AI na oba k.
Ograde unaprijed: doza p operativna je (udio signala
zamijenjen permutiranim naspram udio maski s
permutiranim retrievalom; nije dokazana jednaka
informacijska doza); REL_MIX kaznjava winner's curse
preko svih reprezentanta, CON_PERM ostavlja tocnu
evaluaciju kandidata (zato sekundarni modovi i
matched-multiplicity kontrola); ConPsi ovdje je
retrieval reprezentanta, ne pravi meki ConPsi;
VAR/RELA pojacanja nose prior dizajnera; ista
data/CRN; jedna os CORR=4; beam raste s k; endpointi
K1/K2 poznati iz LI-7, nova informacija je oblik
krivulja, p50, mala doza i kompenzacija.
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
HERE = os.path.dirname(os.path.abspath(__file__))
DOSES = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
DOSES75 = [0, 0.1, 0.25, 0.5, 0.75, 1]
REPL = {8: {'gen': 196, 'k0': 0.159,
            67.5: (0.872, 172, 141), 75: (0.488, 92, 38),
            's0': {67.5: (0.846, 167), 75: (0.396, 72)},
            'k1': (0.068, 2), 'k2': (0.416, 57),
            'rela': (0.904, 179), 'var': 0.953},
        16: {'gen': 197, 'k0': 0.053,
             67.5: (0.656, 129, 60), 75: (0.156, 26, 1),
             's0': {67.5: (0.651, 128), 75: (0.116, 18)},
             'k1': (0.036, 0), 'k2': (0.061, 0),
             'rela': (0.704, 139), 'var': 0.860}}


def sub_env(env, m):
    lit, ym, full, n = env
    hm = (1 << m) - 1
    return ([l & hm for l in lit], ym & hm, hm, m)


def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    base = L6.Base(k, d, pool, state)
    breps = L7.beam_reps(base)
    beam_idx = sorted(base.beam_set)
    pos = {i: j for j, i in enumerate(beam_idx)}
    ref_best, _ = L6.Selector(
        base, envs[ID.name(50)]).select(L6.V())
    ref_leader = ref_best[2]
    base_e = min(pool.values(), key=lambda t: t[0])[1]
    res = {'generated': generated,
           'K0_cf': float(AB.metrics(base_e, d)['cf'])}

    def seed(tag):
        return 20261500 + 100000 * k + 100 * rep + tag

    # permutirano ConPsi mapiranje (LI-7 K2, seed2)
    rng2 = random.Random(seed(2))
    perm_idx = beam_idx[:]
    rng2.shuffle(perm_idx)
    perm_map = dict(zip(beam_idx, perm_idx))
    # ugnijezdeni redoslijed korupcije maski (seed13)
    order = beam_idx[:]
    random.Random(seed(13)).shuffle(order)
    corrupt_rank = {i: r for r, i in enumerate(order)}
    N = len(beam_idx)

    # tablica kandidata: svi min-size reprezentanti +
    # pool reprezentant po maski (flag pool)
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
            v = (float(m['cf']), bool(m['equiv']),
                 bool(e == ref_leader),
                 bin(base.varmask(e)).count('1'),
                 int(base.expr_sz(e)))
            met_cache[e] = v
        return v
    cf = np.array([met(e)[0] for _, e, _, _, _ in cand])
    equiv = np.array([met(e)[1] for _, e, _, _, _ in cand])
    ilead = np.array([met(e)[2] for _, e, _, _, _ in cand])
    nvar = np.array([met(e)[3] for _, e, _, _, _ in cand],
                    dtype=float)
    sz = np.array([met(e)[4] for _, e, _, _, _ in cand],
                   dtype=float)
    seq = np.array([s for _, _, s, _, _ in cand])
    mask_pos = np.array([pos[i] for i, _, _, _, _ in cand])
    errA = np.array([base.errA[i] for i, _, _, _, _ in cand])
    is_pool = np.array([c[3] for c in cand])
    is_minseq = np.array([c[4] for c in cand])
    # indeks min-seq reprezentanta svake maske
    minseq_idx = {}
    for j, c in enumerate(cand):
        if c[4]:
            minseq_idx[c[0]] = j
    pool_idx = {c[0]: j for j, c in enumerate(cand) if c[3]}

    def pick(score, allowed):
        idx = np.where(allowed)[0]
        j = idx[np.lexsort((seq[idx], score[idx]))[0]]
        return j

    def record(j, errB):
        return {'cf': float(cf[j]), 'equiv': bool(equiv[j]),
                'I_leader': bool(ilead[j]),
                'leader_errb': float(errB[j]),
                'nvar': float(nvar[j]), 'size': float(sz[j])}

    for w in (67.5, 75):
        env = envs[ID.name(w)]
        ee = L7.EnvErr(env)
        sel = L6.Selector(base, env)
        best, mem = sel.select(L6.V())
        r = AB.metrics(best[2], d)
        res[f'W{w}_FULL'] = {'cf': float(r['cf']),
                             'equiv': bool(r['equiv']),
                             'Q': len(mem)}
        errB = np.array([ee.err(e) for _, e, _, _, _ in cand])
        ee_perm = L7.EnvErr(AB.permuted_env(env, seed(1)))
        errBp = np.array([ee_perm.err(e)
                          for _, e, _, _, _ in cand])
        own = ~is_pool
        doses = DOSES if w == 67.5 else DOSES75
        variants = {}
        # S0 / reference
        variants['S0'] = pick(errB / 2, own)
        if w == 67.5:
            variants['S0_RELA'] = pick(0.5 * errA + errB / 2,
                                       own)
            variants['S0_VAR'] = pick(
                errB / 2 + 0.01 * (nvar - 4), own)
            # tocna LI-11 VAR definicija: kandidat po maski
            # = min-errB reprezentant, score s0+0.01(nvar-4)
            maskrep = np.zeros(len(cand), dtype=bool)
            for j in range(N):
                idxs = np.where(own & (mask_pos == j))[0]
                maskrep[idxs[np.lexsort(
                    (seq[idxs], errB[idxs]))[0]]] = True
            variants['S0_VAR_MASKREP'] = pick(
                errB / 2 + 0.01 * (nvar - 4), maskrep)
        # primarne doze
        for p in doses:
            if p == 0:
                continue
            variants[f'REL_MIX_{p}'] = pick(
                ((1 - p) * errB + p * errBp) / 2, own)
            ncorr = int(round(p * N))
            corrupted = {i for i in beam_idx
                         if corrupt_rank[i] < ncorr}
            allowed = np.array([
                (not is_pool[j]) and
                (beam_idx[mask_pos[j]] not in corrupted)
                for j in range(len(cand))])
            for i in corrupted:
                allowed[minseq_idx[perm_map[i]]] = True
            variants[f'CON_PERM_{p}'] = pick(errB / 2, allowed)
        if w == 67.5:
            # sekundarni modovi
            for m in (64, 48, 32, 16):
                ee_m = L7.EnvErr(sub_env(env, m))
                errBm = np.array([ee_m.err(e)
                                  for _, e, _, _, _ in cand])
                variants[f'REL_SUB_{m}'] = pick(errBm / 2, own)
            for p in (0.2, 0.4, 0.6, 0.8, 1):
                ncorr = int(round(p * N))
                corrupted = {i for i in beam_idx
                             if corrupt_rank[i] < ncorr}
                allowed = np.array([
                    (not is_pool[j]) and
                    (beam_idx[mask_pos[j]] not in corrupted)
                    for j in range(len(cand))])
                for i in corrupted:
                    allowed[pool_idx[i]] = True
                variants[f'CON_POOL_{p}'] = pick(errB / 2,
                                                 allowed)
            for p in DOSES[1:]:
                variants[f'REL_1PERMASK_{p}'] = pick(
                    ((1 - p) * errB + p * errBp) / 2,
                    is_minseq)
            variants['REL_1PERMASK_0'] = pick(errB / 2,
                                              is_minseq)
            # kompenzacija
            for p in (0.5, 1):
                mix = ((1 - p) * errB + p * errBp) / 2
                variants[f'REL_MIX_{p}_RELA'] = pick(
                    0.5 * errA + mix, own)
                variants[f'REL_MIX_{p}_VAR'] = pick(
                    mix + 0.01 * (nvar - 4), own)
                ncorr = int(round(p * N))
                corrupted = {i for i in beam_idx
                             if corrupt_rank[i] < ncorr}
                allowed = np.array([
                    (not is_pool[j]) and
                    (beam_idx[mask_pos[j]] not in corrupted)
                    for j in range(len(cand))])
                for i in corrupted:
                    allowed[minseq_idx[perm_map[i]]] = True
                variants[f'CON_PERM_{p}_RELA'] = pick(
                    0.5 * errA + errB / 2, allowed)
                variants[f'CON_PERM_{p}_VAR'] = pick(
                    errB / 2 + 0.01 * (nvar - 4), allowed)
        for name, j in variants.items():
            res[f'W{w}_{name}'] = record(j, errB)
    return res


def auc_neg(scores, labels):
    """AUC(-score -> label True); None ako jedna klasa."""
    pos = [-s for s, y in zip(scores, labels) if y]
    neg = [-s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0
               for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def trapz(y, x):
    return float(np.trapz(y, x))


def p50_of(tr, doses):
    if tr[0] <= 0.5:
        return float(doses[0])
    for a in range(1, len(doses)):
        if tr[a] <= 0.5:
            t = (tr[a - 1] - 0.5) / (tr[a - 1] - tr[a])
            return float(doses[a - 1]
                         + t * (doses[a] - doses[a - 1]))
    return None  # >1 cenzurirano


def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    k0 = np.array([r['K0_cf'] for r in reps])
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated "
          f"{gen}/{REPL[k]['gen']} K0 {k0.mean():.3f} ===")
    assert gen == REPL[k]['gen']
    assert round(float(k0.mean()), 3) == REPL[k]['k0']
    out = {'k': k, 'generated': gen, 'k0_cf': float(k0.mean()),
           'cells': {}}
    rng = np.random.default_rng(20262100 + k)
    B = 10000
    idx = rng.integers(0, REPS, size=(B, REPS))
    for w in (67.5, 75):
        full = [r[f'W{w}_FULL'] for r in reps]
        fcf = float(np.mean([x['cf'] for x in full]))
        feq = sum(x['equiv'] for x in full)
        facc = sum(x['Q'] <= 2 for x in full)
        assert (round(fcf, 3), feq, facc) == REPL[k][w], \
            (fcf, feq, facc)
        den = np.array([x['cf'] for x in full]) - k0
        names = sorted({key[len(f'W{w}_'):] for r in reps
                        for key in r
                        if key.startswith(f'W{w}_')
                        and key != f'W{w}_FULL'})
        cell = {}
        cfmat = {}
        for name in names:
            rows = [r[f'W{w}_{name}'] for r in reps]
            cfs = np.array([x['cf'] for x in rows])
            cfmat[name] = cfs
            dcore = cfs - k0
            cell[name] = {
                'cf': float(cfs.mean()),
                'equiv_n': int(sum(x['equiv'] for x in rows)),
                'I_leader': float(np.mean(
                    [x['I_leader'] for x in rows])),
                'leader_errb': float(np.mean(
                    [x['leader_errb'] for x in rows])),
                'auc': auc_neg(
                    [x['leader_errb'] for x in rows],
                    [x['equiv'] for x in rows]),
                'tr': float(dcore.mean() / den.mean())}
        # replikacije
        s0 = cell['S0']
        assert (round(s0['cf'], 3), s0['equiv_n']) == \
            REPL[k]['s0'][w]
        if w == 67.5:
            assert (round(cell['REL_MIX_1']['cf'], 3),
                    cell['REL_MIX_1']['equiv_n']) == REPL[k]['k1']
            assert (round(cell['CON_PERM_1']['cf'], 3),
                    cell['CON_PERM_1']['equiv_n']) == REPL[k]['k2']
            assert (round(cell['S0_RELA']['cf'], 3),
                    cell['S0_RELA']['equiv_n']) == REPL[k]['rela']
            assert round(cell['S0_VAR_MASKREP']['cf'], 3) \
                == REPL[k]['var']
        print(f"W{w} replikacije OK (FULL {fcf:.3f}/{feq}/"
              f"{facc}, S0 {s0['cf']:.3f}/{s0['equiv_n']})")
        doses = DOSES if w == 67.5 else DOSES75
        for name in names:
            c = cell[name]
            print(f"W{w} {name:20s} CF {c['cf']:.3f} ekviv "
                  f"{c['equiv_n']:3d} I {c['I_leader']:.3f} "
                  f"AUC {c['auc'] if c['auc'] is None else round(c['auc'],3)} "
                  f"TR {c['tr']:.3f}")
        # TR krivulje + bootstrap
        def tr_curve(prefix, ds):
            return np.array([cell['S0']['tr'] if p == 0 else
                             cell[f'{prefix}_{p}']['tr']
                             for p in ds])
        def boot_tr(prefix, ds):
            cols = []
            den_b = den[idx].mean(axis=1)
            k0_b = k0[idx].mean(axis=1)
            for p in ds:
                cfs = cfmat['S0'] if p == 0 else \
                    cfmat[f'{prefix}_{p}']
                cols.append((cfs[idx].mean(axis=1) - k0_b)
                            / den_b)
            return np.array(cols).T  # B x doses
        rel_tr = tr_curve('REL_MIX', doses)
        con_tr = tr_curve('CON_PERM', doses)
        rel_b = boot_tr('REL_MIX', doses)
        con_b = boot_tr('CON_PERM', doses)
        ai = trapz(con_tr, doses) - trapz(rel_tr, doses)
        ai_b = (np.trapz(con_b, doses, axis=1)
                - np.trapz(rel_b, doses, axis=1))
        ai_ci = [float(np.percentile(ai_b, 2.5)),
                 float(np.percentile(ai_b, 97.5))]
        ai_p = float(2 * min(np.mean(ai_b <= 0),
                             np.mean(ai_b >= 0)))
        p50_rel = p50_of(rel_tr, doses)
        p50_con = p50_of(con_tr, doses)
        i01 = doses.index(0.1)
        small_rel = float(rel_tr[0] - rel_tr[i01])
        small_con = float(con_tr[0] - con_tr[i01])
        small_b = ((rel_b[:, 0] - rel_b[:, i01])
                   - (con_b[:, 0] - con_b[:, i01]))
        small_ci = [float(np.percentile(small_b, 2.5)),
                    float(np.percentile(small_b, 97.5))]
        small_p = float(2 * min(np.mean(small_b <= 0),
                                np.mean(small_b >= 0)))
        end_b = rel_b[:, -1] - con_b[:, -1]
        end_ci = [float(np.percentile(end_b, 2.5)),
                  float(np.percentile(end_b, 97.5))]
        end_p = float(2 * min(np.mean(end_b <= 0),
                              np.mean(end_b >= 0)))
        print(f"W{w} TR REL {np.round(rel_tr,3)}")
        print(f"W{w} TR CON {np.round(con_tr,3)}")
        print(f"W{w} AI {ai:+.3f} CI[{ai_ci[0]:+.3f},"
              f"{ai_ci[1]:+.3f}] p {ai_p:.4f} p50 REL "
              f"{p50_rel} CON {p50_con} mali pad REL "
              f"{small_rel:.3f} CON {small_con:.3f} razlika "
              f"CI[{small_ci[0]:+.3f},{small_ci[1]:+.3f}] "
              f"endpoint razlika {rel_tr[-1]-con_tr[-1]:+.3f} "
              f"CI[{end_ci[0]:+.3f},{end_ci[1]:+.3f}]")
        cell_out = {'variants': cell, 'doses': doses,
                    'rel_tr': rel_tr.tolist(),
                    'con_tr': con_tr.tolist(),
                    'AI': ai, 'AI_ci': ai_ci, 'AI_p': ai_p,
                    'p50_rel': p50_rel, 'p50_con': p50_con,
                    'small_drop_rel': small_rel,
                    'small_drop_con': small_con,
                    'small_diff_ci': small_ci,
                    'small_p': small_p,
                    'endpoint_diff': float(rel_tr[-1]
                                           - con_tr[-1]),
                    'endpoint_ci': end_ci,
                    'endpoint_p': end_p}
        if w == 67.5:
            # sekundarne asimetrije
            q_sub = [0, 0.2, 0.4, 0.6, 0.8]
            sub_tr = [cell['S0']['tr']] + [
                cell[f'REL_SUB_{m}']['tr']
                for m in (64, 48, 32, 16)]
            pool_tr = [cell['S0']['tr']] + [
                cell[f'CON_POOL_{p}']['tr']
                for p in (0.2, 0.4, 0.6, 0.8)]
            ai2 = (trapz(pool_tr, q_sub)
                   - trapz(sub_tr, q_sub)) / 0.8
            one_tr = [cell[f'REL_1PERMASK_{p}']['tr']
                      for p in DOSES]
            ai3 = trapz(con_tr, doses) - trapz(one_tr, doses)
            print(f"sekundarno AI2 (POOL-SUB) {ai2:+.3f} "
                  f"SUB TR {np.round(sub_tr,3)} POOL TR "
                  f"{np.round(pool_tr,3)}")
            print(f"sekundarno AI3 (CON-1PERMASK) {ai3:+.3f} "
                  f"1PERMASK TR {np.round(one_tr,3)}")
            cell_out['AI2'] = ai2
            cell_out['AI3'] = ai3
            cell_out['sub_tr'] = sub_tr
            cell_out['pool_tr'] = pool_tr
            cell_out['onepermask_tr'] = one_tr
            # kompenzacija
            rescue = {}
            for p in (0.5, 1):
                for base_name, suf in (
                        (f'REL_MIX_{p}', 'RELA'),
                        (f'REL_MIX_{p}', 'VAR'),
                        (f'CON_PERM_{p}', 'RELA'),
                        (f'CON_PERM_{p}', 'VAR')):
                    deg = cell[base_name]['cf']
                    rec = cell[f'{base_name}_{suf}']['cf']
                    denom = cell['S0']['cf'] - deg
                    rescue[f'{base_name}_{suf}'] = {
                        'cf_deg': deg, 'cf_rescue': rec,
                        'rescue_frac': (rec - deg) / denom
                        if denom else None}
                    print(f"rescue {base_name}+{suf}: "
                          f"{deg:.3f}->{rec:.3f} "
                          f"frac {rescue[f'{base_name}_{suf}']['rescue_frac']:.3f}")
            cell_out['rescue'] = rescue
        out['cells'][str(w)] = cell_out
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
    print('LI-13 asimetricna nuznost, 200 ponavljanja '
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
                      {key: (round(v['cf'], 3), v['equiv'])
                       for key, v in r.items()
                       if isinstance(v, dict) and 'cf' in v})
            continue
        cache = f'{HERE}/cache_li13_k{k}.json'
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
        c = results[k]['cells']['67.5']
        for lab, key in (('AI', 'AI_p'),
                         ('small', 'small_p'),
                         ('endpoint', 'endpoint_p')):
            fam.append(max(c[key], 1 / 10000))
            labels.append(f'k{k}_{lab}')
    adj = holm(fam)
    print('\n=== Holm primarna obitelj (6) ===')
    for lab, p, a in zip(labels, fam, adj):
        print(f'{lab}: p={p:.4f} Holm={a:.4f}')
    crit = {}
    for k in (8, 16):
        c = results[k]['cells']['67.5']
        p50r = c['p50_rel'] if c['p50_rel'] is not None else 9
        p50c = c['p50_con'] if c['p50_con'] is not None else 9
        crit[k] = {
            'AI': c['AI'], 'AI_ci': c['AI_ci'],
            'p50_rel': c['p50_rel'], 'p50_con': c['p50_con'],
            'rel_primary': bool(c['AI'] >= 0.10
                                and c['AI_ci'][0] > 0
                                and p50r < p50c),
            'con_primary': bool(c['AI'] <= -0.10
                                and c['AI_ci'][1] < 0
                                and p50c < p50r),
            'symmetric': bool(abs(c['AI']) < 0.05),
            'AI2': c['AI2'], 'AI3': c['AI3'],
            'robust_sign': bool(
                np.sign(c['AI2']) == np.sign(c['AI'])
                and np.sign(c['AI3']) == np.sign(c['AI']))}
        print(f"k={k} kriteriji {crit[k]}")
    if all(crit[k]['rel_primary'] for k in (8, 16)):
        verdict = ('LI-13 REL_B PRIMARAN: AI>=0.10 CI>0 i '
                   'p50_REL<p50_CON na oba k (nositelj/'
                   'organizacija, ConPsi most)')
    elif all(crit[k]['con_primary'] for k in (8, 16)):
        verdict = ('LI-13 ConPsi PRIMARAN: AI<=-0.10 CI<0 '
                   'i p50_CON<p50_REL na oba k')
    elif all(crit[k]['symmetric'] for k in (8, 16)):
        verdict = ('LI-13 SIMETRICNA JEZGRA: |AI|<0.05 '
                   'na oba k')
    else:
        verdict = ('LI-13 DJELOMICNA/MIJESANA asimetrija: '
                   'kriteriji primarnosti/simetrije ne na '
                   'oba k')
    robust = all(crit[k]['robust_sign'] for k in (8, 16))
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)
    print(f"Robusnost predznaka (AI2/AI3): {robust}")
    json.dump({'results': results,
               'holm': dict(zip(labels, adj)),
               'criteria': {str(k): v for k, v in crit.items()},
               'verdict': verdict, 'robust_sign': robust},
              open(f'{HERE}/rezultati_li13_asymmetry.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
