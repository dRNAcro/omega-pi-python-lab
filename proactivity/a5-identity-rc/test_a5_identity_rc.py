#!/usr/bin/env python3
"""
Test identiteta I(W) i relacijske kompatibilnosti RC(W)
(A5 stability) - STVARNO, PRIJEDLOG, nije kanon.
2026-12-15. Copilotova presuda AR115: dosad se mjerila
performansa/diskriminacija (CF, AUC, TR, QS), ne identitet
organizacije; ne znamo degradira li jezgra ili okolina
postaje nekompatibilna. Ovaj test definira I(W) i RC(W)
na istom aparatu/CRN-u kao srednja celija/ablation
(k=8 BEAM=128, k=16 BEAM=512, CORR=4, 200 ponavljanja
po k, mreza W50..85), search se stvarno ponovno izvodi
po ponavljanju jer cacheovi ne cuvaju identitet izraza.

DEFINICIJE (zakljucane prije pokretanja):
  Referenca je W50 (plato; ista okolina, slab stres).
  Za svako ponavljanje i W, eps-kvorum Q(W) je skup
  clanova eps=0.02 oko stability vodje (isti aparat).
  Clan se identificira prvenstveno MASKOM (inducirana
  relacija na train okolini), sekundarno izrazom
  (sintaksa); razliciti izrazi iste maske ista su
  relacija, razlicita sintaksa.
  I(W)  = Jaccard(Qmask(W), Qmask(W50))
          identitet organizacije kvoruma kroz transfer:
          1 = ista organizacija, 0 = disjunktna.
  RC(W) = |Qmask(W) cap Qmask(W50)| / |Qmask(W50)|
          relacijska kompatibilnost: udio referentnih
          relacija jezgre koje su i dalje unutar eps
          od vodje u domeni W (jezgra prisutna i
          kompatibilna), neovisno o razrjedjenju.
  P(W)  = |presjek| / |Qmask(W)|  (preciznost/dilucija;
          I je odredjen parom RC,P).
  Delta_ref(W) = s_W(e_ref) - s_W(vodja_W) >= 0,
          score-gap referentnog vodje u domeni W;
          RC(W) visok uz Delta_ref<=eps znaci da je
          referentna relacija jos gotovo optimalna.
  Sekundarno: I_expr (Jaccard izraza), vodja identican
  izraz/maska kao referenca, strukturna slicnost vodje
  (Jaccard multiskupa varijabli prema referenci, obje
  uzrocne varijable prisutne, broj razlicitih mamaca),
  |Q(W)|, CF i udio ekvivalentnih izbora (performansa,
  za usporedbu, nije dio I/RC).
  Kontrole: (a) shuffled referenca - Qmask(W50) iz
  sljedeceg ponavljanja (ciklicki), I_shuf/RC_shuf
  baseline za velicinu skupova; (b) permutirane oznake
  druge okoline na W67.5/75/85 (isti seed shema kao
  ablation K2), I_perm/RC_perm prema istoj referenci.

KRITERIJI (prije pokretanja, po k):
  Replikacija tocna (odstupanje = stani): generated
  196/197; CF/ekviv/accept(Q<=2) W67.5 0.872/172/141,
  W70 0.810/159, W72.5 0.653/127/65, W75 0.488/92/38,
  W85 0.071/6/2 (k=8) i 0.656/129/60, 0.414/79,
  0.255/46/9, 0.156/26/1, 0.032/0/0 (k=16).
  DISOCIJACIJA identitet/kompatibilnost podrzana ako
  postoji celija W>=70 sa srednjim CF<=0.50 (performansa
  kolabirala) i RC>=0.70 i I<=0.35, uz bootstrap 95% CI
  RC donja granica >0.50 i I gornja <0.50. Tada jezgrene
  relacije opstaju/kompatibilne su dok je organizacija
  kvoruma razrijedjena/promijenjena - degradacija nije
  nestanak jezgre.
  REDOSLIJED poluprijelaza: W50x = interpolirani W pri
  kojem srednja krivulja pada na 0.50, za I, RC i udio
  ekvivalentnih. RC-persistencija ako
  W50x(RC)-W50x(I)>=2.5 i bootstrap CI razlike >0;
  obrnuto ako <=-2.5 i CI <0; inace zajedno/neodluceno.
  Kontrola: na celiji disocijacije (ili W75 ako je nema)
  RC-RC_shuf>0.20 (CI>0) trazi se da RC nije artefakt
  velicine kvoruma; I_perm/RC_perm opisno.
  Bootstrap upareni preko ponavljanja, 10000, fiksni seed.
Ograde unaprijed: referenca W50 i eps=0.02 izbori su
dizajnera; Q(W50) cesto je malen pa je RC gruba
(0/1 po ponavljanju kad je |Qref|=1); maska je relacija
na train uzorku, ne apstraktna semantika; isti CRN kao
raniji testovi (nije svjeza potvrda); jedna os CORR=4;
beam raste s k; okolinu/gramatiku/mamce dao dizajner.
I/RC ovdje su operacionalizacije prijedloga, ne kanonske
definicije I/RC iz REF formalizma.
"""
import json, math, os, random, statistics, sys
from collections import Counter
import numpy as np
from multiprocessing import Pool
for _p in ('a5-ablation-w675-w85', 'a5-coverage-scaling',
           'a5-cf-multi', 'a5-adversarial', 'a5-q-gate',
           'a5-retention'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_ablation_w675_w85 as AB
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data, masks_of
from test_a5_q_gate import BEAMS, EPS_MAIN

REPS = 200
GRID = [50, 60, 65, 67.5, 70, 72.5, 75, 77.5, 80, 82.5, 85]
PERM_CELLS = [67.5, 75, 85]
REF = 50
HERE = os.path.dirname(os.path.abspath(__file__))
REPLICATION = {
    8: {'generated': 196,
        67.5: (0.872, 172, 141), 70: (0.810, 159, None),
        72.5: (0.653, 127, 65), 75: (0.488, 92, 38),
        85: (0.071, 6, 2)},
    16: {'generated': 197,
         67.5: (0.656, 129, 60), 70: (0.414, 79, None),
         72.5: (0.255, 46, 9), 75: (0.156, 26, 1),
         85: (0.032, 0, 0)},
}

def name(a):
    a = int(a) if float(a).is_integer() else a
    return f'W{a}C4'

def gen_envs_grid(k):
    """Isti bazni izvucaji/CRN kao ablation gen_envs."""
    rng = random.Random(20261226)
    spur = list(range(2, 2 + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            a, c = rng.randrange(2), rng.randrange(2)
            lab = a ^ c
            u_spur = [rng.random() for _ in spur]
            u_noise = rng.random()
            u_flip = [rng.random(), rng.random()]
            base.append((a, c, lab, u_spur, u_noise, u_flip))
        def build(agree):
            X, y = [], []
            for a, c, lab, u_spur, u_noise, u_flip in base:
                x = [a, c] + [0] * k
                if u_flip[0] < 0.04:
                    x[0] = 1 - x[0]
                if u_flip[1] < 0.04:
                    x[1] = 1 - x[1]
                for idx, j in enumerate(spur):
                    x[j] = lab if u_spur[idx] < agree else 1 - lab
                yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
                X.append(x); y.append(yy)
            lit, ym, full = masks_of(X, y, 2 + k)
            return (lit, ym, full, 80)
        out.append({name(a): build(a / 100) for a in GRID})
    return out

def analyze_full(k, d, state, masks_sorted, env):
    """Ista logika kao AB.analyze_pick, ali vraca i clanove
    eps-kvoruma (score, seq, izraz, maska) i vodju."""
    lit_e, ym_e, full_e, n_e = env
    memo = {}
    def mask_e(x):
        m = memo.get(id(x))
        if m is not None:
            return m
        if x[0] == 'lit':
            m = lit_e[x[1]] if not x[2] else (~lit_e[x[1]]) & full_e
        elif x[0] == 'not':
            m = (~mask_e(x[1])) & full_e
        elif x[0] == 'and':
            m = mask_e(x[1]) & mask_e(x[2])
        else:
            m = mask_e(x[1]) | mask_e(x[2])
        memo[id(x)] = m
        return m
    def winner(mask, sz, err_a, mp):
        cand = None
        for e, seq in mp.items():
            err_e = (mask_e(e) ^ ym_e).bit_count() / n_e
            s = (err_a + err_e) / 2 + AB.SIZE_PENALTY * sz
            if cand is None or (s, seq) < (cand[0], cand[1]):
                cand = (s, seq, e, mask)
        return cand
    clean = d['clean']
    coverage = False
    best = None
    members = []
    if clean in state:
        sz, mp = state[clean]
        err_a = (clean ^ d['ym']).bit_count() / M.N_TRAIN
        cand = winner(clean, sz, err_a, mp)
        coverage = bool(AB.is_equiv(cand[2]))
        best = cand
        members.append(cand)
    for mask, sz, err_a, mp in masks_sorted:
        if mask == clean:
            continue
        bound = err_a / 2 + AB.SIZE_PENALTY * sz
        if best is not None and bound > best[0] + 0.03:
            break
        cand = winner(mask, sz, err_a, mp)
        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
            best = cand
        if cand[0] <= best[0] + 0.03:
            members.append(cand)
    mem = [c for c in members if c[0] <= best[0] + EPS_MAIN]
    return best, mem, coverage

def expr_vars(e, out=None):
    if out is None:
        out = []
    if e[0] == 'lit':
        out.append(e[1])
    elif e[0] == 'not':
        expr_vars(e[1], out)
    else:
        expr_vars(e[1], out); expr_vars(e[2], out)
    return out

def expr_size(e):
    if e[0] == 'lit':
        return 1
    if e[0] == 'not':
        return 1 + expr_size(e[1])
    return 1 + expr_size(e[1]) + expr_size(e[2])

def score_in_env(e, d, env):
    lit_e, ym_e, full_e, n_e = env
    mask_a = M.eval_mask(e, d['lit'], d['full'])
    err_a = (mask_a ^ d['ym']).bit_count() / M.N_TRAIN
    mask_e = M.eval_mask(e, lit_e, full_e)
    err_e = (mask_e ^ ym_e).bit_count() / n_e
    return (err_a + err_e) / 2 + AB.SIZE_PENALTY * expr_size(e)

def cell_record(k, d, state, masks_sorted, env, ref):
    best, mem, cov = analyze_full(k, d, state, masks_sorted, env)
    e = best[2]
    qmask = sorted({c[3] for c in mem})
    qexpr = sorted({repr(c[2]) for c in mem})
    met = AB.metrics(e, d)
    rec = {
        'cf': met['cf'], 'equiv': met['equiv'], 'coverage': cov,
        'Q': len(mem), 'qmask': [str(m) for m in qmask],
        'qexpr': qexpr, 'leader': repr(e),
        'leader_mask': str(best[3]), 'leader_score': best[0],
        'leader_vars': expr_vars(e),
    }
    if ref is not None:
        qm, qe = set(qmask), set(qexpr)
        rm, re_ = ref['qmask_set'], ref['qexpr_set']
        inter = len(qm & rm)
        rec['I'] = inter / len(qm | rm)
        rec['RC'] = inter / len(rm)
        rec['P'] = inter / len(qm)
        rec['I_expr'] = len(qe & re_) / len(qe | re_)
        rec['leader_exact'] = (e == ref['leader_e'])
        rec['leader_mask_same'] = (best[3] == ref['leader_mask'])
        lv, rv = Counter(rec['leader_vars']), Counter(ref['leader_vars'])
        rec['var_jaccard'] = (sum((lv & rv).values())
                              / sum((lv | rv).values()))
        rec['delta_ref'] = score_in_env(ref['leader_e'], d, env) - best[0]
    rec['both_causal'] = bool({0, 1} <= set(rec['leader_vars']))
    rec['n_spur_vars'] = len({v for v in rec['leader_vars'] if v >= 2})
    return rec, best, mem

def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(d, k, BEAMS[k])
    masks_sorted = sorted(
        ((mask, sz, (mask ^ d['ym']).bit_count() / M.N_TRAIN, mp)
         for mask, (sz, mp) in state.items()),
        key=lambda t: t[2] / 2 + AB.SIZE_PENALTY * t[1])
    # referenca W50 prvo
    ref_rec, ref_best, ref_mem = cell_record(
        k, d, state, masks_sorted, envs[name(REF)], None)
    ref = {
        'qmask_set': {c[3] for c in ref_mem},
        'qexpr_set': {repr(c[2]) for c in ref_mem},
        'leader_e': ref_best[2], 'leader_mask': ref_best[3],
        'leader_vars': ref_rec['leader_vars'],
    }
    # referenca prema samoj sebi: I=RC=P=1, delta=0
    ref_rec.update({'I': 1.0, 'RC': 1.0, 'P': 1.0, 'I_expr': 1.0,
                    'leader_exact': True, 'leader_mask_same': True,
                    'var_jaccard': 1.0, 'delta_ref': 0.0})
    res = {'generated': generated, 'evaluated': evaluated,
           name(REF): ref_rec}
    for a in GRID:
        if a == REF:
            continue
        rec, _, _ = cell_record(k, d, state, masks_sorted,
                                envs[name(a)], ref)
        res[name(a)] = rec
    # permutirana kontrola
    for ci, a in enumerate(PERM_CELLS):
        env_r = AB.permuted_env(
            envs[name(a)],
            20261215 + 100000 * k + 1000 * rep + GRID.index(a))
        rec, _, _ = cell_record(k, d, state, masks_sorted, env_r, ref)
        res[name(a) + '_perm'] = rec
    return res

def boot_means(mat, seed, B=10000):
    """mat: celije x ponavljanja -> sredine, CI, bootstrap sredine."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, mat.shape[1], size=(B, mat.shape[1]))
    bm = mat[:, idx].mean(axis=2)
    return bm

def ci_of(bm_row):
    return [float(np.percentile(bm_row, 2.5)),
            float(np.percentile(bm_row, 97.5))]

def interp_cross(xs, ys, level=0.5):
    for i in range(len(xs) - 1):
        if (ys[i] - level) * (ys[i + 1] - level) <= 0 and ys[i] != ys[i + 1]:
            return xs[i] + (level - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return None

def auc_score(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    assert gen == REPLICATION[k]['generated'], (k, gen)
    # shuffled referenca (ciklicki sljedeci rep)
    for i, r in enumerate(reps):
        ref_shuf = {int(m) for m in reps[(i + 1) % REPS][name(REF)]['qmask']}
        for a in GRID:
            qm = {int(m) for m in r[name(a)]['qmask']}
            inter = len(qm & ref_shuf)
            r[name(a)]['I_shuf'] = inter / len(qm | ref_shuf)
            r[name(a)]['RC_shuf'] = inter / len(ref_shuf)
    keys = ['I', 'RC', 'P', 'I_expr', 'cf', 'Q', 'delta_ref',
            'var_jaccard', 'I_shuf', 'RC_shuf']
    mats = {key: np.array([[r[name(a)][key] for r in reps]
                           for a in GRID], dtype=float)
            for key in keys}
    mats['equiv'] = np.array([[r[name(a)]['equiv'] for r in reps]
                              for a in GRID], dtype=float)
    mats['leader_exact'] = np.array(
        [[r[name(a)]['leader_exact'] for r in reps] for a in GRID],
        dtype=float)
    mats['both_causal'] = np.array(
        [[r[name(a)]['both_causal'] for r in reps] for a in GRID],
        dtype=float)
    boots = {key: boot_means(mats[key], 20261250 + k)
             for key in mats}
    cells = {}
    for i, a in enumerate(GRID):
        c = {}
        for key in mats:
            c[key] = float(mats[key][i].mean())
            c[key + '_ci'] = ci_of(boots[key][i])
        c['equiv_n'] = int(mats['equiv'][i].sum())
        c['accept_q2'] = sum(1 for r in reps if r[name(a)]['Q'] <= 2)
        c['delta_ref_median'] = float(np.median(mats['delta_ref'][i]))
        c['qref_size'] = float(np.mean(
            [len(r[name(REF)]['qmask']) for r in reps]))
        c['auc_I_equiv'] = auc_score(mats['I'][i], mats['equiv'][i])
        c['auc_RC_equiv'] = auc_score(mats['RC'][i], mats['equiv'][i])
        cells[a] = c
    # replikacija
    for a, exp in REPLICATION[k].items():
        if a == 'generated':
            continue
        e_cf, e_eq, e_acc = exp
        c = cells[a]
        ok = (round(c['cf'], 3) == e_cf and c['equiv_n'] == e_eq
              and (e_acc is None or c['accept_q2'] == e_acc))
        print(f"  Replikacija k={k} {name(a)}: CF {c['cf']:.3f} "
              f"(ocekivano {e_cf}), ekviv {c['equiv_n']} ({e_eq}), "
              f"accept {c['accept_q2']} ({e_acc}) -> "
              + ("OK" if ok else "ODSTUPANJE"))
        assert ok, (k, a, c)
    # permutirana kontrola
    perm = {}
    for a in PERM_CELLS:
        pm = {key: np.array([r[name(a) + '_perm'][key] for r in reps],
                            dtype=float)
              for key in ('I', 'RC', 'cf', 'Q')}
        perm[a] = {key: float(pm[key].mean()) for key in pm}
        perm[a]['equiv_n'] = sum(r[name(a) + '_perm']['equiv']
                                 for r in reps)
    # disocijacija
    diss_cells = []
    for a in GRID:
        if a < 70:
            continue
        c = cells[a]
        if (c['cf'] <= 0.50 and c['RC'] >= 0.70 and c['I'] <= 0.35
                and c['RC_ci'][0] > 0.50 and c['I_ci'][1] < 0.50):
            diss_cells.append(a)
    # poluprijelazi + bootstrap razlike RC-I
    cross = {key: interp_cross(GRID, mats[key].mean(axis=1))
             for key in ('I', 'RC', 'equiv', 'cf')}
    B = boots['I'].shape[1]
    diffs, valid = [], 0
    for j in range(B):
        ci_ = interp_cross(GRID, boots['I'][:, j])
        cr = interp_cross(GRID, boots['RC'][:, j])
        if ci_ is not None and cr is not None:
            diffs.append(cr - ci_); valid += 1
    diff_ci = ci_of(np.array(diffs)) if diffs else None
    if (cross['RC'] is not None and cross['I'] is not None
            and cross['RC'] - cross['I'] >= 2.5
            and diff_ci and diff_ci[0] > 0):
        order = 'RC-persistencija'
    elif (cross['RC'] is not None and cross['I'] is not None
          and cross['RC'] - cross['I'] <= -2.5
          and diff_ci and diff_ci[1] < 0):
        order = 'I-persistencija (obrnuto)'
    else:
        order = 'zajedno/neodluceno'
    # kontrola na celiji disocijacije ili W75
    ctrl_a = diss_cells[0] if diss_cells else 75
    i_ctrl = GRID.index(ctrl_a)
    rc_diff_boot = boots['RC'][i_ctrl] - boots['RC_shuf'][i_ctrl]
    ctrl = {'cell': ctrl_a,
            'rc_minus_shuf': float(mats['RC'][i_ctrl].mean()
                                   - mats['RC_shuf'][i_ctrl].mean()),
            'rc_minus_shuf_ci': ci_of(rc_diff_boot)}
    return {'k': k, 'beam': BEAMS[k], 'generated': int(gen),
            'cells': {str(a): cells[a] for a in GRID},
            'perm': {str(a): perm[a] for a in PERM_CELLS},
            'dissociation_cells': diss_cells,
            'crossings': cross,
            'crossing_diff_rc_minus_i': (
                None if cross['RC'] is None or cross['I'] is None
                else cross['RC'] - cross['I']),
            'crossing_diff_ci': diff_ci,
            'crossing_boot_valid_frac': valid / B,
            'order': order, 'control': ctrl}

def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') else [8, 16]
    print('Test identiteta I(W)/RC(W), 200 ponavljanja po k, '
          'kriteriji prije pokretanja'
          + (' [QUICK 2]' if quick else ''), flush=True)
    out = {}
    for k in ks:
        data = gen_data(k)
        envs = gen_envs_grid(k)
        n = 2 if quick else REPS
        args = [(k, rep, data[rep], envs[rep]) for rep in range(n)]
        if quick:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, 'gen', r['generated'],
                      {name(a): (round(r[name(a)]['cf'], 3),
                                 r[name(a)]['Q'],
                                 round(r[name(a)]['I'], 3),
                                 round(r[name(a)]['RC'], 3))
                       for a in GRID})
            continue
        cache = f'{HERE}/cache_identity_k{k}.json'
        reps = json.load(open(cache)) if os.path.exists(cache) else []
        print(f'  Cache k={k}: {len(reps)}/{REPS}', flush=True)
        with Pool(int(os.environ.get('POOL_N', '4'))) as p:
            while len(reps) < REPS:
                chunk = args[len(reps):len(reps) + 10]
                reps.extend(p.map(run_rep, chunk))
                json.dump(reps, open(cache, 'w'))
                print(f'  Napredak k={k}: {len(reps)}/{REPS}', flush=True)
        res = analyze(k, reps)
        out[k] = res
        print(f"\n=== k={k} BEAM={res['beam']} generated "
              f"{res['generated']}/{REPS} |Qref| sredina "
              f"{res['cells']['50']['qref_size']:.2f} ===")
        print(f"  {'W':>5s} {'I':>6s} {'RC':>6s} {'P':>6s} "
              f"{'Iexpr':>6s} {'CF':>6s} {'ekviv':>6s} {'|Q|':>7s} "
              f"{'dRefMed':>8s} {'leadEx':>6s} {'varJac':>6s} "
              f"{'bothC':>6s} {'RCshuf':>6s}")
        for a in GRID:
            c = res['cells'][str(a)]
            print(f"  {a:5g} {c['I']:6.3f} {c['RC']:6.3f} {c['P']:6.3f} "
                  f"{c['I_expr']:6.3f} {c['cf']:6.3f} {c['equiv_n']:4d} "
                  f"{c['Q']:7.1f} {c['delta_ref_median']:8.4f} "
                  f"{c['leader_exact']:6.3f} {c['var_jaccard']:6.3f} "
                  f"{c['both_causal']:6.3f} {c['RC_shuf']:6.3f}")
            print(f"        I CI[{c['I_ci'][0]:.3f},{c['I_ci'][1]:.3f}] "
                  f"RC CI[{c['RC_ci'][0]:.3f},{c['RC_ci'][1]:.3f}] "
                  f"CF CI[{c['cf_ci'][0]:.3f},{c['cf_ci'][1]:.3f}] "
                  f"AUC(I->ekviv)={c['auc_I_equiv']} "
                  f"AUC(RC->ekviv)={c['auc_RC_equiv']}")
        for a in PERM_CELLS:
            pm = res['perm'][str(a)]
            print(f"  perm {name(a)}: I={pm['I']:.3f} RC={pm['RC']:.3f} "
                  f"CF={pm['cf']:.3f} ekviv={pm['equiv_n']} "
                  f"|Q|={pm['Q']:.1f}")
        print(f"  Disocijacija celije: {res['dissociation_cells']}")
        print(f"  Poluprijelazi W50x: {res['crossings']}")
        print(f"  Razlika RC-I prijelaz: "
              f"{res['crossing_diff_rc_minus_i']} "
              f"CI{res['crossing_diff_ci']} "
              f"(bootstrap valjan {res['crossing_boot_valid_frac']:.3f}) "
              f"-> {res['order']}")
        print(f"  Kontrola {res['control']}")
    if quick:
        return
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    for k, res in out.items():
        print(f"  k={k}: disocijacija={bool(res['dissociation_cells'])} "
              f"{res['dissociation_cells']}, redoslijed={res['order']}, "
              f"kontrola={res['control']}")
    json.dump(out, open(f'{HERE}/rezultati_identity_rc.json', 'w'),
              indent=1, default=str)

if __name__ == '__main__':
    main()
