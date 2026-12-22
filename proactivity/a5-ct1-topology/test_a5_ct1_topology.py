#!/usr/bin/env python3
"""
CT-1 Core Topology Test - STVARNO, PRIJEDLOG, nije kanon.
2026-12-16. Copilot AR133: nakon falsifikacije ConPsi
(zamjenjiv most) i REL_B (7 REL_X varijanti bez REL_B
nadmasuje S0), pitanje nije koji je jedinstveni REL nego
sto je zajednicko pobjednickoj klasi: REL_B, X7, top3,
top7. Mjeriti stupanj cvorova, motive, collider
frekvenciju, duljinu putova, centralnost i kompatibilnost
s bridge slojem; cilj izdvojiti invarijantu klase.

OPERACIONALIZACIJA ZAKLJUCANA PRIJE POKRETANJA:
 Aparat/CRN isti LI-3..LI-14/REL_X: 200 ponavljanja po k,
 k=8 BEAM=128 / k=16 BEAM=512, CORR=4, search stvarno
 ponovno izveden po ponavljanju (cache samo za nastavak
 ovog testa). Primarna celija W67.5 za REL_B/S0.
 Pobjednicka klasa (selektori): REL_B (=S0, argmin errB/2),
 X1_SPARSE2, X2_SPARSE3, X5_NVAR03, X6_COLLIDER,
 X7_CORRPEN, X10_SPARSE2_C6, X11_COLLIDER_C6 (definicije
 tocno kao REL_X test). Top3 razlicita mehanizma unaprijed:
 X7, X1, X5. Top7 = svih 7 REL_X pobjednika.
 Kontrole: A1_RELA (errA sam), X3_MDL02 (errA+0.02*size)
 kao pale varijante, te beam pool (jedan min-seq min-size
 reprezentant po beam maski) kao pozadinska distribucija.
 Znacajke izraza vodje: nvar, size, depth, listovi,
 operatori and/or/not, root op, kanonski motiv (komutativno
 sortirano stablo), semantika (equiv XOR, XNOR), tocan
 uzrocni skup {0,1}, oba uzrocna, udio uzrocnih literala,
 spurious razlicitih, stupnjevi varijabli (pojavljivanja),
 max udio stupnja, entropija stupnjeva, duljine putova
 listova (sredina/max), dubina uzrocnih listova, balans
 korijena, collider par (tocan par, vodja unutar para,
 oba collider cvora), srednji/max |corr(var,y)|.
 Bridge kompatibilnost: za masku vodje reprezentanti
 ConPsi (min-seq min-size), C3 (max-seq), C6 (min-nvar):
 ekvivalentnost, isti izraz kao vodja, CF reprezentanta.
KRITERIJI PRIJE POKRETANJA:
 Replikacija tocna (odstupanje=stani): generated 196/197;
 FULL W67.5 0.872/172/141 i 0.656/129/60; S0 0.846/167 i
 0.651/128; X7 CF/ekviv 0.990/196 i 0.994/197;
 X1 0.982/196 i 0.987/197; collider par tocan 200/200.
 Binarna znacajka je INVARIJANTA KLASE ako je prevalencija
 medju JEDINSTVENIM pobjednickim izrazima (dedup po
 ponavljanju preko REL_B+top7, duplikati mehanizama ne
 napuhuju) >=0.90 na OBA k I razdvaja od kontrola:
 prevalencija u palim kontrolama (A1+X3) <=0.50 ili
 razlika >=0.40 na oba k. Kontinuirana znacajka je
 invarijanta ako je CV<=0.20 na oba k i |standardizirana
 razlika prema kontrolama|>=1 na oba k.
 Razdvajanje unaprijed: SEMANTICKE znacajke (equiv, tocni
 uzrocni skup, oba uzrocna, bez spurious) mogu biti
 tautologija jer su pobjednici birani po CF-u; SINTAKTICKE
 (size, depth, operatori, motiv, putovi, stupnjevi) i
 BRIDGE znacajke nisu. Presuda:
  - SINTAKTICKA TOPOLOGIJA PODRZANA: >=1 sintakticka/
    bridge invarijanta po kriteriju na oba k.
  - SAMO SEMANTICKA KLASA: invarijante postoje, ali sve
    su semanticke; klasa je klasa ekvivalencije, ne
    topoloski motiv.
  - NEMA INVARIJANTE: nijedna znacajka ne prolazi.
 Bootstrap 10000 uparenih ponavljanja za prevalencije
 jedinstvenih pobjednika i razlike prema kontrolama.
Ograde unaprijed: znacajke/pragovi izbori dizajnera; ista
data/CRN (nije svjeza potvrda); jedna os CORR=4; beam
raste s k; gramatika/istina (2 uzrocne, XOR) dizajnerova;
pool vec sadrzi ekvivalentan izraz 196/197 pa je selekcija
u pitanju, ne generacija; topologija stabla izraza nije
kauzalni graf okoline (collider se mjeri zasebno iz train
raspodjele kao u REL_X).
"""
import json, math, os, sys
from collections import Counter
import numpy as np
from multiprocessing import Pool
for _p in ('a5-relx-search', 'a5-li7-sufficiency',
           'a5-li6-minimal', 'a5-identity-rc',
           'a5-ablation-w675-w85', 'a5-coverage-scaling',
           'a5-adversarial', 'a5-q-gate'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_relx_search as RX
import test_a5_li7_sufficiency as L7
import test_a5_li6_minimal as L6
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data, is_equiv
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
WINNERS = ['REL_B', 'X1_SPARSE2', 'X2_SPARSE3', 'X5_NVAR03',
           'X6_COLLIDER', 'X7_CORRPEN', 'X10_SPARSE2_C6',
           'X11_COLLIDER_C6']
TOP3 = ['X7_CORRPEN', 'X1_SPARSE2', 'X5_NVAR03']
CONTROLS = ['A1_RELA', 'X3_MDL02']
REPL = {8: {'gen': 196, 'FULL': (0.872, 172, 141),
            'S0': (0.846, 167), 'X7': (0.990, 196),
            'X1': (0.982, 196)},
        16: {'gen': 197, 'FULL': (0.656, 129, 60),
             'S0': (0.651, 128), 'X7': (0.994, 197),
             'X1': (0.987, 197)}}
SEMANTIC = {'equiv', 'exact_causal_set', 'both_causal',
            'no_spurious', 'xnor'}


def canon(e):
    if e[0] == 'lit':
        return f"{'~' if e[2] else ''}x{e[1]}"
    if e[0] == 'not':
        return f"!({canon(e[1])})"
    a, b = sorted([canon(e[1]), canon(e[2])])
    return f"({a}{'&' if e[0] == 'and' else '|'} {b})".replace(' ', '')


def tree_stats(e):
    """Listovi, operatori, dubine putova, stupnjevi."""
    leaves, ops, depths, causal_depths = [], Counter(), [], []
    def walk(x, depth):
        if x[0] == 'lit':
            leaves.append(x[1]); depths.append(depth)
            if x[1] in (0, 1):
                causal_depths.append(depth)
            return 1
        ops[x[0]] += 1
        if x[0] == 'not':
            return 1 + walk(x[1], depth + 1)
        return 1 + walk(x[1], depth + 1) + walk(x[2], depth + 1)
    size = walk(e, 0)
    def depth_of(x):
        if x[0] == 'lit':
            return 0
        if x[0] == 'not':
            return 1 + depth_of(x[1])
        return 1 + max(depth_of(x[1]), depth_of(x[2]))
    def size_of(x):
        if x[0] == 'lit':
            return 1
        if x[0] == 'not':
            return 1 + size_of(x[1])
        return 1 + size_of(x[1]) + size_of(x[2])
    balance = 0.0
    if e[0] in ('and', 'or'):
        balance = abs(size_of(e[1]) - size_of(e[2])) / max(size - 1, 1)
    deg = Counter(leaves)
    tot = len(leaves)
    shares = np.array([c / tot for c in deg.values()])
    entropy = float(-(shares * np.log2(shares)).sum()) if tot else 0.0
    return {
        'size': float(size), 'depth': float(depth_of(e)),
        'n_leaves': float(tot),
        'n_and': float(ops['and']), 'n_or': float(ops['or']),
        'n_not': float(ops['not']),
        'root_and': float(e[0] == 'and'),
        'root_or': float(e[0] == 'or'),
        'root_not': float(e[0] == 'not'),
        'path_mean': float(np.mean(depths)),
        'path_max': float(np.max(depths)),
        'causal_path_mean': float(np.mean(causal_depths))
            if causal_depths else float('nan'),
        'balance': float(balance),
        'max_degree_share': float(shares.max()) if tot else 0.0,
        'degree_entropy': entropy,
        'causal_leaf_share': float(
            sum(1 for v in leaves if v in (0, 1)) / tot),
        'deg_x0': float(deg.get(0, 0)), 'deg_x1': float(deg.get(1, 0)),
        'deg_spur_max': float(max([deg.get(v, 0)
                                   for v in deg if v >= 2],
                                  default=0)),
    }


def is_xnor(e):
    # ekvivalencija s NOT (x0 XOR x1): equiv od not(e)
    return bool(is_equiv(('not', e)))


def features(e, base, d, pair, acorr):
    vm = base.varmask(e)
    vs = [v for v in range(2 + base.k) if (vm >> v) & 1]
    f = tree_stats(e)
    met = AB.metrics(e, d)
    f.update({
        'cf': float(met['cf']), 'equiv': float(bool(met['equiv'])),
        'xnor': float(is_xnor(e)),
        'nvar': float(len(vs)),
        'exact_causal_set': float(vs == [0, 1]),
        'both_causal': float(0 in vs and 1 in vs),
        'no_spurious': float(all(v in (0, 1) for v in vs)),
        'n_spurious': float(sum(1 for v in vs if v >= 2)),
        'nvar_le2': float(len(vs) <= 2),
        'within_collider_pair': float(
            all(v in pair for v in vs)),
        'both_collider': float(pair[0] in vs and pair[1] in vs),
        'corr_mean': float(np.mean([acorr[v] for v in vs]))
            if vs else 0.0,
        'corr_max': float(np.max([acorr[v] for v in vs]))
            if vs else 0.0,
        'motif': canon(e),
        'expr': repr(e),
    })
    return f


def run_rep(args):
    k, rep, d, envs = args
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    base = L6.Base(k, d, pool, state)
    breps = L7.beam_reps(base)
    beam_idx = sorted(base.beam_set)
    res = {'generated': generated}
    cand = []
    for i in beam_idx:
        items = breps[i]
        e_v, s_v = min(items, key=lambda t: (
            base.varmask(t[0]).bit_count(), t[1]))
        cand.append((i, e_v, s_v, 'varrep'))
        for e, s in items:
            cand.append((i, e, s, 'allrep'))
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
        corrpen += ((vmask >> v) & 1).astype(float) * acorr[v]
    corrpen = corrpen / np.maximum(nvar, 1)
    pair, pair_s = RX.collider_pair(d, n_vars)
    pair_mask = (1 << pair[0]) | (1 << pair[1])
    in_pair = (vmask & ~pair_mask) == 0
    res['collider_pair'] = list(pair)
    res['collider_true'] = bool(pair == (0, 1))
    res['collider_score'] = float(pair_s)

    def pick(score, allowed):
        idx = np.where(allowed)[0]
        return idx[np.lexsort((seq[idx], score[idx]))[0]]

    ms = kind == 'allrep'
    vr = kind == 'varrep'
    env = envs[ID.name(67.5)]
    ee = L7.EnvErr(env)
    errB = np.array([ee.err(e) for _, e, _, _ in cand])
    picks = {
        'REL_B': pick(errB / 2, ms),
        'A1_RELA': pick(errA / 2, ms),
        'X3_MDL02': pick(errA + 0.02 * size, ms),
        'X1_SPARSE2': pick(errA, ms & (nvar <= 2)),
        'X2_SPARSE3': pick(errA, ms & (nvar <= 3)),
        'X5_NVAR03': pick(errA + 0.03 * nvar, ms),
        'X6_COLLIDER': pick(errA, ms & in_pair)
            if (ms & in_pair).any()
            else pick(errA, ms & (nvar <= 2)),
        'X7_CORRPEN': pick(errA + 0.10 * corrpen, ms),
        'X10_SPARSE2_C6': pick(errA, vr & (nvar <= 2)),
        'X11_COLLIDER_C6': pick(errA, vr & in_pair)
            if (vr & in_pair).any()
            else pick(errA, vr & (nvar <= 2)),
    }
    # FULL replikacija
    sel = L6.Selector(base, env)
    best, mem = sel.select(L6.V())
    fm = AB.metrics(best[2], d)
    res['FULL'] = {'cf': float(fm['cf']),
                   'equiv': bool(fm['equiv']),
                   'accept': bool(len(mem) <= 2)}
    # znacajke + bridge po selektoru
    out = {}
    for nm, j in picks.items():
        i, e = cand[j][0], cand[j][1]
        f = features(e, base, d, pair, acorr)
        items = breps[i]
        reps = {
            'conpsi': min(items, key=lambda t: t[1])[0],
            'c3': max(items, key=lambda t: t[1])[0],
            'c6': min(items, key=lambda t: (
                base.varmask(t[0]).bit_count(), t[1]))[0],
        }
        for rn, re_ in reps.items():
            rm = AB.metrics(re_, d)
            f[f'bridge_{rn}_equiv'] = float(bool(rm['equiv']))
            f[f'bridge_{rn}_same'] = float(re_ == e)
            f[f'bridge_{rn}_cf'] = float(rm['cf'])
        f['n_reps_mask'] = float(len(items))
        out[nm] = f
    res['sel'] = out
    # beam pool pozadina: min-seq rep po maski
    pool_feats = []
    for i in beam_idx:
        e = min(breps[i], key=lambda t: t[1])[0]
        pool_feats.append(features(e, base, d, pair, acorr))
    agg = {}
    for key in pool_feats[0]:
        if key in ('motif', 'expr'):
            continue
        vals = [pf[key] for pf in pool_feats
                if not math.isnan(pf[key])]
        agg[key] = float(np.mean(vals)) if vals else float('nan')
    agg['n_masks'] = float(len(pool_feats))
    agg['motif_distinct'] = float(
        len({pf['motif'] for pf in pool_feats}))
    res['pool'] = agg
    return res


BIN_KEYS = ['equiv', 'xnor', 'exact_causal_set', 'both_causal',
            'no_spurious', 'nvar_le2', 'within_collider_pair',
            'both_collider', 'root_and', 'root_or', 'root_not',
            'bridge_conpsi_equiv', 'bridge_c3_equiv',
            'bridge_c6_equiv', 'bridge_conpsi_same',
            'bridge_c3_same', 'bridge_c6_same']
CONT_KEYS = ['nvar', 'size', 'depth', 'n_leaves', 'n_and',
             'n_or', 'n_not', 'path_mean', 'path_max',
             'causal_path_mean', 'balance', 'max_degree_share',
             'degree_entropy', 'causal_leaf_share', 'deg_x0',
             'deg_x1', 'deg_spur_max', 'n_spurious',
             'corr_mean', 'corr_max', 'n_reps_mask',
             'bridge_conpsi_cf', 'bridge_c3_cf', 'bridge_c6_cf']


def boot_mean_ci(per_rep_vals, rng, B=10000):
    """per_rep_vals: lista po ponavljanju (sredina unutar
    ponavljanja); bootstrap preko ponavljanja."""
    a = np.array(per_rep_vals, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return float('nan'), [float('nan')] * 2
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return float(a.mean()), [float(np.percentile(bm, 2.5)),
                             float(np.percentile(bm, 97.5))]


def analyze(k, reps):
    gen = sum(r['generated'] for r in reps)
    assert gen == REPL[k]['gen'], gen
    full = [r['FULL'] for r in reps]
    got = (round(float(np.mean([x['cf'] for x in full])), 3),
           sum(x['equiv'] for x in full),
           sum(x['accept'] for x in full))
    assert got == REPL[k]['FULL'], got
    for nm, key in (('REL_B', 'S0'), ('X7_CORRPEN', 'X7'),
                    ('X1_SPARSE2', 'X1')):
        rows = [r['sel'][nm] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               int(sum(x['equiv'] for x in rows)))
        assert got == REPL[k][key], (nm, got)
    coll = sum(r['collider_true'] for r in reps)
    assert coll == REPS, coll
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated {gen} "
          f"collider {coll}/{REPS} replikacije OK ===")
    rng = np.random.default_rng(20262600 + k)
    out = {'k': k, 'generated': gen, 'selectors': {},
           'unique_winners': {}, 'controls': {}, 'pool': {}}
    # po selektoru
    for nm in WINNERS + CONTROLS:
        rows = [r['sel'][nm] for r in reps]
        s = {'cf': float(np.mean([x['cf'] for x in rows])),
             'equiv_n': int(sum(x['equiv'] for x in rows))}
        for key in BIN_KEYS + CONT_KEYS:
            vals = [x[key] for x in rows
                    if not math.isnan(x[key])]
            s[key] = float(np.mean(vals)) if vals else None
            if key in CONT_KEYS and vals:
                s[key + '_sd'] = float(np.std(vals))
                s[key + '_median'] = float(np.median(vals))
        s['motif_top'] = Counter(
            x['motif'] for x in rows).most_common(5)
        s['motif_distinct'] = len({x['motif'] for x in rows})
        out['selectors'][nm] = s
        print(f"{nm:<16} CF {s['cf']:.3f} ekviv {s['equiv_n']:3d} "
              f"nvar {s['nvar']:.2f} size {s['size']:.2f} "
              f"depth {s['depth']:.2f} exact {s['exact_causal_set']:.3f} "
              f"motiva {s['motif_distinct']}")
    # jedinstveni pobjednici po ponavljanju (dedup izraz)
    uniq_per_rep = []
    for r in reps:
        seen = {}
        for nm in WINNERS:
            seen[r['sel'][nm]['expr']] = r['sel'][nm]
        uniq_per_rep.append(list(seen.values()))
    out['unique_per_rep_mean'] = float(
        np.mean([len(u) for u in uniq_per_rep]))
    print(f"jedinstvenih pobjednickih izraza po ponavljanju: "
          f"{out['unique_per_rep_mean']:.2f} od {len(WINNERS)} selektora")
    # kontrole zdruzeno po ponavljanju
    ctrl_per_rep = [[r['sel'][nm] for nm in CONTROLS]
                    for r in reps]
    for key in BIN_KEYS:
        wv = [np.mean([x[key] for x in u]) for u in uniq_per_rep]
        cv = [np.mean([x[key] for x in c]) for c in ctrl_per_rep]
        wm, wci = boot_mean_ci(wv, rng)
        cm, _ = boot_mean_ci(cv, rng)
        diff = [a - b for a, b in zip(wv, cv)]
        dm, dci = boot_mean_ci(diff, rng)
        poolm = float(np.mean([r['pool'].get(key, float('nan')) for r in reps]))
        out['unique_winners'][key] = {
            'prev': wm, 'ci': wci, 'control_prev': cm,
            'diff': dm, 'diff_ci': dci, 'pool_prev': poolm}
        print(f"BIN {key:<24} pobj {wm:.3f} CI[{wci[0]:.3f},"
              f"{wci[1]:.3f}] kontrola {cm:.3f} pool {poolm:.3f} "
              f"diff {dm:+.3f}")
    for key in CONT_KEYS:
        wv = [np.mean([x[key] for x in u
                       if not math.isnan(x[key])])
              for u in uniq_per_rep]
        cv = [np.mean([x[key] for x in c
                       if not math.isnan(x[key])])
              for c in ctrl_per_rep]
        wm, wci = boot_mean_ci(wv, rng)
        cm, _ = boot_mean_ci(cv, rng)
        # CV na razini jedinstvenih izraza (sva ponavljanja)
        allw = [x[key] for u in uniq_per_rep for x in u
                if not math.isnan(x[key])]
        allc = [x[key] for c in ctrl_per_rep for x in c
                if not math.isnan(x[key])]
        sdw, sdc = np.std(allw), np.std(allc)
        pooled = math.sqrt((sdw ** 2 + sdc ** 2) / 2)
        smd = (np.mean(allw) - np.mean(allc)) / pooled \
            if pooled > 0 else 0.0
        cvv = sdw / abs(np.mean(allw)) if np.mean(allw) else \
            float('inf')
        poolm = float(np.mean([r['pool'].get(key, float('nan')) for r in reps]))
        out['unique_winners'][key] = {
            'mean': wm, 'ci': wci, 'sd': float(sdw),
            'cv': float(cvv), 'control_mean': cm,
            'smd': float(smd), 'pool_mean': poolm,
            'median': float(np.median(allw))}
        print(f"CONT {key:<24} pobj {wm:.3f} sd {sdw:.3f} "
              f"CV {cvv:.3f} kontrola {cm:.3f} pool {poolm:.3f} "
              f"SMD {smd:+.2f}")
    # motivi jedinstvenih pobjednika
    motifs = Counter(x['motif'] for u in uniq_per_rep for x in u)
    total = sum(motifs.values())
    out['motif_top'] = [(m, c, c / total)
                        for m, c in motifs.most_common(10)]
    out['motif_distinct'] = len(motifs)
    out['motif_total'] = total
    print(f"motiva jedinstvenih pobjednika: {len(motifs)} "
          f"od {total} izraza; top:")
    for m, c, sh in out['motif_top'][:5]:
        print(f"  {sh:.3f} ({c}) {m}")
    # top3 / top7 prevalencije kljucnih znacajki
    for label, names in (('top3', TOP3),
                         ('top7', WINNERS[1:])):
        sub = {}
        for key in ('equiv', 'exact_causal_set', 'nvar_le2',
                    'size', 'depth'):
            vals = [r['sel'][nm][key] for r in reps
                    for nm in names]
            sub[key] = float(np.mean(vals))
        out[label] = sub
        print(f"{label}: " + ' '.join(
            f"{kk}={vv:.3f}" for kk, vv in sub.items()))
    out['pool'] = {key: float(np.mean([r['pool'][key]
                                       for r in reps]))
                   for key in reps[0]['pool']}
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('CT-1 topologija klase, 200 ponavljanja po k, '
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
                print(k, r['generated'], r['collider_pair'],
                      {nm: (round(r['sel'][nm]['cf'], 3),
                            r['sel'][nm]['motif'])
                       for nm in WINNERS})
            continue
        cache = f'{HERE}/cache_ct1_k{k}.json'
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
    # invarijante po kriteriju (oba k)
    inv_bin, inv_cont = [], []
    for key in BIN_KEYS:
        if all(results[k]['unique_winners'][key]['prev'] >= 0.90
               and (results[k]['unique_winners'][key]
                    ['control_prev'] <= 0.50
                    or results[k]['unique_winners'][key]
                    ['diff'] >= 0.40)
               for k in (8, 16)):
            inv_bin.append(key)
    for key in CONT_KEYS:
        if all(results[k]['unique_winners'][key]['cv'] <= 0.20
               and abs(results[k]['unique_winners'][key]['smd'])
               >= 1.0 for k in (8, 16)):
            inv_cont.append(key)
    syntactic = [x for x in inv_bin + inv_cont
                 if x not in SEMANTIC]
    semantic = [x for x in inv_bin + inv_cont if x in SEMANTIC]
    print('\n=== Invarijante po kriteriju prije pokretanja ===')
    print(f'binarne: {inv_bin}')
    print(f'kontinuirane: {inv_cont}')
    print(f'semanticke: {semantic}')
    print(f'sintakticke/bridge: {syntactic}')
    if syntactic:
        verdict = ('SINTAKTICKA TOPOLOGIJA PODRZANA: '
                   f'{syntactic} invarijante klase na oba k '
                   f'(uz semanticke {semantic})')
    elif semantic:
        verdict = ('SAMO SEMANTICKA KLASA: invarijante su '
                   f'{semantic}; klasa je klasa ekvivalencije/'
                   'uzrocnog skupa, bez sintaktickog topoloskog '
                   'motiva po kriteriju')
    else:
        verdict = ('NEMA INVARIJANTE: nijedna znacajka ne '
                   'prolazi kriterij na oba k')
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)
    json.dump({'results': results, 'inv_bin': inv_bin,
               'inv_cont': inv_cont, 'semantic': semantic,
               'syntactic': syntactic, 'verdict': verdict},
              open(f'{HERE}/rezultati_ct1_topology.json', 'w'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
