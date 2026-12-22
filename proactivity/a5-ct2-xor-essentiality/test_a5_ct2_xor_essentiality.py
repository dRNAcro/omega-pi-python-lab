#!/usr/bin/env python3
"""
CT-2 XOR Essentiality Test - STVARNO, PRIJEDLOG, nije kanon.
2026-12-16. Copilot AR134: CT-1 odbacio topolosku jezgru,
zajednicki je semanticki XOR motiv. Pitanje: je li XOR
motiv uzrok ili posljedica? Copilotov dizajn:
 X1 topologija const, XOR OFF
 X2 topologija random, XOR ON
 X3 XOR x2
 X4 XOR -> XNOR
Mjeriti AUC, CF, TR, CI, Cl. Ako XOR prezivi sve
topologije, a topologija ne prezivi bez XOR-a, XOR je
novi kandidat jezgre.

OPERACIONALIZACIJA ZAKLJUCANA PRIJE POKRETANJA:
 Aparat/CRN isti LI-3..LI-14/REL_X/CT-1: 200 ponavljanja
 po k, k=8 BEAM=128 / k=16 BEAM=512, CORR=4, primarno
 W67.5, sekundarno W75 (samo REL_B, okolina B). Search
 stvarno ponovno izveden po ponavljanju i po uvjetu
 istine. Kandidati: svi min-size reprezentanti beam maski
 (allrep kao CT-1). Selektori: REL_B (argmin errB/2),
 X7_CORRPEN (errA+0.10*corrpen), X1_SPARSE2 (errA,
 nvar<=2), MDL (errA+0.008*size, dijagnostika osjetljivosti
 na velicinu/topologiju). Primarni selektori REL_B i X7.
 Uvjeti:
  BASE        izvorni pool, istina XOR.
  X1_NOXOR    uklonjeni svi XOR-ekvivalentni kandidati;
              ostatak poola (topoloska distribucija gotovo
              ista, prijavljuje se size/depth sredina
              prije/poslije) nepromijenjen. [XOR OFF]
  X1_TWIN     svaki XOR-ekvivalentan kandidat zamijenjen
              blizancem iste topologije (ista stabla,
              jedna polaritet lista okrenuta, iste
              varijable): topologija tocno const,
              semantika nije XOR. Scoreovi ponovno
              izracunati. [XOR OFF, topologija const]
  X2_SCRAMBLE svaki XOR-ekvivalentan kandidat zamijenjen
              slucajnom (seed po ponavljanju/kandidatu)
              semantikom-ocuvanom formom drukcije
              topologije (dvostruka negacija, apsorpcija,
              redundantne grane nad uzrocim varijablama,
              De Morgan XNOR-negacija, drugi motiv):
              semantika tocno XOR, topologija random,
              nvar/corrpen/err nepromijenjeni, size raste.
              [XOR ON, topologija random]
  X3_DUP      XOR-ekvivalentni kandidati duplicirani x2
              u poolu (doslovno pojacanje x2).
  X3_BONUS    oracle bonus -0.02 na score XOR-
              ekvivalentnih kandidata (osjetljivost;
              koristi oracle oznaku, nije mehanizam).
  X4_XNOR     istina XNOR umjesto XOR, isti CRN izvucaji
              (isti x0/x1, spur uniformi, sum, flipovi;
              spur prati novu oznaku), novi search.
              [XOR -> XNOR]
  X5_AND      istina AND (x0&x1), isti CRN, novi search.
              Sekundarna kontrola pracenja istine.
 Metrike po uvjetu/selektoru: CF (Acc_after/Acc_before),
 ekviv prema istini uvjeta (n/200), udio XOR-motiva
 (ekvivalentan XOR-u) medu vodjama, size/depth vodje,
 AUC(-score vodje -> ekviv vodje) preko ponavljanja,
 TR = srednji CF uvjeta / srednji CF BASE (isti selektor),
 upareni Delta CF prema BASE s bootstrap CI95 (10000) i
 Holm korekcijom primarne obitelji (X1_NOXOR, X1_TWIN,
 X2_SCRAMBLE, X3_DUP, X4_XNOR x REL_B/X7 x k = 20).
 CI/Cl (ST-1) ne racunaju se: primarna celija je jedna
 (W67.5), profil raspada kroz W nije dio ovog dizajna;
 umjesto toga Delta CI. To je odstupanje od Copilotova
 popisa metrika, zapisano unaprijed.
KRITERIJI PRIJE POKRETANJA:
 Replikacija BASE tocna (odstupanje=stani): generated
 196/197; REL_B CF/ekviv 0.846/167 i 0.651/128;
 X7 0.990/196 i 0.994/197.
 XOR JEZGRA (essentiality) podrzana samo ako SVE na oba k
 za oba primarna selektora:
  (a) nuznost: Delta CF X1_NOXOR <= -0.20 i CI gornja <0;
  (b) topologija nebitna: Delta CF X2_SCRAMBLE >= -0.05;
  (c) motiv ustraje protiv istine: u X4_XNOR udio
      XOR-vodja >=0.50 i ekviv prema XNOR <=0.50.
 XOR POSLJEDICA ISTINE ako na oba k za oba primarna
 selektora u X4_XNOR: ekviv prema XNOR unutar 0.10 od
 BASE ekviv stope (ili visa) I udio XOR-vodja <=0.10;
 tada motiv prati istinu, nije jezgra neovisna o istini.
 TOPOLOGIJA BITNA ako Delta CF X2_SCRAMBLE <= -0.20 na
 oba k za primarni selektor (ocekivano samo MDL, jer
 REL_B/X7 score ne cita topologiju osim kroz err/corrpen
 koji su scrambleom ocuvani - to je unaprijed poznata
 trivijalnost dijela dizajna i tako se prijavljuje).
 Inace: MJESOVITO, prijavljuje se sto podaci pokazuju.
Ograde unaprijed: istina XOR, gramatika i 2 uzrocne
varijable dizajnerove, pa je (a) dijelom tautologija
(uklanjanje tocnih kandidata mora stetiti selekciji po
gresci); razdvajajuci test je X4/X5 intervencija istine.
Ista data/CRN (nije svjeza potvrda); jedna os CORR=4;
beam raste s k; pool vec sadrzi ekvivalentan izraz
196/197 (selekcija, ne generacija); scramble forme i
twin pravilo izbori dizajnera; X3_BONUS oracle.
"""
import json, math, os, random, sys
from collections import Counter
import numpy as np
from multiprocessing import Pool
for _p in ('a5-relx-search', 'a5-li7-sufficiency',
           'a5-li6-minimal', 'a5-identity-rc',
           'a5-ablation-w675-w85', 'a5-coverage-scaling',
           'a5-adversarial', 'a5-q-gate'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_li7_sufficiency as L7
import test_a5_li6_minimal as L6
import test_a5_identity_rc as ID
import test_a5_ablation_w675_w85 as AB
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import gen_data, is_equiv, masks_of
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
SELECTORS = ['REL_B', 'X7_CORRPEN', 'X1_SPARSE2', 'MDL']
PRIMARY = ['REL_B', 'X7_CORRPEN']
CONDS = ['BASE', 'X1_NOXOR', 'X1_TWIN', 'X2_SCRAMBLE',
         'X3_DUP', 'X3_BONUS', 'X4_XNOR', 'X5_AND']
REPL = {8: {'gen': 196, 'REL_B': (0.846, 167),
            'X7_CORRPEN': (0.990, 196)},
        16: {'gen': 197, 'REL_B': (0.651, 128),
             'X7_CORRPEN': (0.994, 197)}}
TRUTHS = {'xor': lambda a, c: a ^ c,
          'xnor': lambda a, c: 1 - (a ^ c),
          'and': lambda a, c: a & c}


def gen_data_truth(k, truth):
    """Isti CRN/RNG slijed kao gen_data, lab = truth(x0,x1).
    Za truth='xor' mora tocno replicirati gen_data."""
    f = TRUTHS[truth]
    rng = random.Random(20261224)
    spur = list(range(2, 2 + k))
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            x = [rng.randrange(2), rng.randrange(2)] + [0] * k
            lab = f(x[0], x[1])
            for j in spur:
                x[j] = lab if rng.random() < agree else 1 - lab
            X.append(x); y.append(lab)
        return X, y
    raw = []
    for _ in range(REPS):
        Xtr, yc = gen(M.N_TRAIN, 0.9)
        ytr = [1 - v if rng.random() < M.LABEL_NOISE else v
               for v in yc]
        Xb, yb = gen(M.N_TEST, 0.9)
        Xa, ya = gen(M.N_TEST, 0.1)
        raw.append((Xtr, ytr, Xb, yb, Xa, ya))
    n_vars = 2 + k
    data = []
    for Xtr, ytr, Xb, yb, Xa, ya in raw:
        lit, ym, full = masks_of(Xtr, ytr, n_vars)
        if truth == 'xor':
            clean = lit[0] ^ lit[1]
        elif truth == 'xnor':
            clean = (~(lit[0] ^ lit[1])) & full
        else:
            clean = lit[0] & lit[1]
        data.append({'lit': lit, 'ym': ym, 'full': full,
                     'clean': clean,
                     'before': masks_of(Xb, yb, n_vars),
                     'after': masks_of(Xa, ya, n_vars)})
    return data


def gen_env_truth(k, truth, agrees=(67.5, 75)):
    """Isti CRN kao gen_envs_grid, lab = truth(a,c)."""
    f = TRUTHS[truth]
    rng = random.Random(20261226)
    spur = list(range(2, 2 + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            a, c = rng.randrange(2), rng.randrange(2)
            lab = f(a, c)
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
        out.append({ID.name(a): build(a / 100) for a in agrees})
    return out


def truth_table(e):
    """Vrijednosti izraza na (x0,x1) u {0,1}^2, ostale var=0.
    Samo za izraze nad {0,1}; inace None."""
    vs = set()
    def collect(x):
        if x[0] == 'lit':
            vs.add(x[1])
        elif x[0] == 'not':
            collect(x[1])
        else:
            collect(x[1]); collect(x[2])
    collect(e)
    if not vs <= {0, 1}:
        return None
    def ev(x, a, c):
        if x[0] == 'lit':
            v = a if x[1] == 0 else c
            return 1 - v if x[2] else v
        if x[0] == 'not':
            return 1 - ev(x[1], a, c)
        if x[0] == 'and':
            return ev(x[1], a, c) & ev(x[2], a, c)
        return ev(x[1], a, c) | ev(x[2], a, c)
    return tuple(ev(e, a, c) for a in (0, 1) for c in (0, 1))


TT = {name: tuple(f(a, c) for a in (0, 1) for c in (0, 1))
      for name, f in TRUTHS.items()}


def equiv_truth(e, truth):
    tt = truth_table(e)
    return bool(tt is not None and tt == TT[truth])


def flip_first_leaf(e):
    if e[0] == 'lit':
        return ('lit', e[1], not e[2]), True
    if e[0] == 'not':
        sub, done = flip_first_leaf(e[1])
        return ('not', sub), done
    sub, done = flip_first_leaf(e[1])
    return (e[0], sub, e[2]), done


X0 = ('lit', 0, False); NX0 = ('lit', 0, True)
X1 = ('lit', 1, False); NX1 = ('lit', 1, True)
SCRAMBLES = [
    lambda e: ('not', ('not', e)),
    lambda e: ('and', e, ('or', X0, NX0)),
    lambda e: ('or', e, ('and', X0, NX0)),
    lambda e: ('and', e, e),
    lambda e: ('and', ('or', e, X0), ('or', e, NX0)),
    lambda e: ('not', ('or', ('and', NX0, NX1),
                              ('and', X0, X1))),
    lambda e: ('or', ('and', X0, NX1), ('and', X1, NX0)),
    lambda e: ('and', ('or', X0, X1), ('or', NX0, NX1)),
]


def expr_size(e):
    if e[0] == 'lit':
        return 1
    if e[0] == 'not':
        return 1 + expr_size(e[1])
    return 1 + expr_size(e[1]) + expr_size(e[2])


def expr_depth(e):
    if e[0] == 'lit':
        return 0
    if e[0] == 'not':
        return 1 + expr_depth(e[1])
    return 1 + max(expr_depth(e[1]), expr_depth(e[2]))


def metrics_truth(e, d, truth):
    lit_b, ym_b, full_b = d['before']
    lit_a, ym_a, full_a = d['after']
    pred_b = M.eval_mask(e, lit_b, full_b)
    pred_a = M.eval_mask(e, lit_a, full_a)
    ab = 1 - (pred_b ^ ym_b).bit_count() / M.N_TEST
    aa = 1 - (pred_a ^ ym_a).bit_count() / M.N_TEST
    return {'cf': aa / ab if ab else float('nan'),
            'aa': aa, 'ab': ab,
            'equiv': float(equiv_truth(e, truth)),
            'xor': float(equiv_truth(e, 'xor')),
            'size': float(expr_size(e)),
            'depth': float(expr_depth(e))}


def build_candidates(k, d, envs):
    """Search + kandidati (allrep beam maski) + scoreovi."""
    pool, state, generated, evaluated = AB.search_state(
        d, k, BEAMS[k])
    base = L6.Base(k, d, pool, state)
    breps = L7.beam_reps(base)
    cand = []
    for i in sorted(base.beam_set):
        for e, s in breps[i]:
            cand.append({'mask_i': i, 'e': e, 'seq': s})
    n_vars = 2 + k
    lit, ym = d['lit'], d['ym']
    n = M.N_TRAIN
    py = ym.bit_count() / n
    acorr = []
    for v in range(n_vars):
        px = lit[v].bit_count() / n
        pxy = (lit[v] & ym).bit_count() / n
        den = (px * (1 - px) * py * (1 - py)) ** 0.5
        acorr.append(abs((pxy - px * py) / den) if den else 0.0)
    ee = {w: L7.EnvErr(envs[ID.name(w)]) for w in (67.5, 75)}
    for c in cand:
        e = c['e']
        vm = base.varmask(e)
        vs = [v for v in range(n_vars) if (vm >> v) & 1]
        c['nvar'] = len(vs)
        c['size'] = expr_size(e)
        c['depth'] = expr_depth(e)
        c['errA'] = base.errA[c['mask_i']]
        c['errB'] = ee[67.5].err(e)
        c['errB75'] = ee[75].err(e)
        c['corrpen'] = (float(np.mean([acorr[v] for v in vs]))
                        if vs else 0.0)
        c['xor'] = equiv_truth(e, 'xor')
    return cand, generated, base, ee, acorr


def rescore(c, base, ee, acorr, k):
    """Scoreovi zamijenjenog izraza (twin/scramble)."""
    e = c['e']
    vm = base.varmask(e)
    vs = [v for v in range(2 + k) if (vm >> v) & 1]
    c['nvar'] = len(vs)
    c['size'] = expr_size(e)
    c['depth'] = expr_depth(e)
    mask = M.eval_mask(e, base_d_lit[0], base_d_lit[1])
    c['errA'] = (mask ^ base_d_lit[2]).bit_count() / M.N_TRAIN
    c['errB'] = ee[67.5].err(e)
    c['errB75'] = ee[75].err(e)
    c['corrpen'] = (float(np.mean([acorr[v] for v in vs]))
                    if vs else 0.0)
    c['xor'] = equiv_truth(e, 'xor')
    return c


base_d_lit = None  # (lit, full, ym) trenutnog ponavljanja


def select(cand, bonus_xor=0.0):
    """Vraca {selektor: (kandidat, score)}; REL_B i na W75."""
    def pick(score_fn, allowed=lambda c: True):
        idx = [i for i, c in enumerate(cand) if allowed(c)]
        fallback = not idx
        if fallback:
            idx = list(range(len(cand)))
        j = min(idx, key=lambda i: (score_fn(cand[i]),
                                    cand[i]['seq']))
        return cand[j], score_fn(cand[j]), fallback
    b = (lambda c: -bonus_xor if c['xor'] else 0.0)
    return {
        'REL_B': pick(lambda c: c['errB'] / 2 + b(c)),
        'REL_B_W75': pick(lambda c: c['errB75'] / 2 + b(c)),
        'X7_CORRPEN': pick(
            lambda c: c['errA'] + 0.10 * c['corrpen'] + b(c)),
        'X1_SPARSE2': pick(lambda c: c['errA'] + b(c),
                           lambda c: c['nvar'] <= 2),
        'MDL': pick(lambda c: c['errA'] + 0.008 * c['size']
                    + b(c)),
    }


def run_rep(args):
    global base_d_lit
    k, rep, datasets, envsets = args
    res = {'conds': {}}
    # --- BASE pool + intervencije ---
    d, envs = datasets['xor'], envsets['xor']
    cand, generated, base, ee, acorr = build_candidates(
        k, d, envs)
    base_d_lit = (d['lit'], d['full'], d['ym'])
    res['generated'] = generated
    res['n_cand'] = len(cand)
    res['n_xor_cand'] = sum(c['xor'] for c in cand)
    res['pool_size_mean'] = float(np.mean(
        [c['size'] for c in cand]))
    res['pool_depth_mean'] = float(np.mean(
        [c['depth'] for c in cand]))
    noxor = [c for c in cand if not c['xor']]
    res['pool_size_mean_noxor'] = float(np.mean(
        [c['size'] for c in noxor]))
    res['pool_depth_mean_noxor'] = float(np.mean(
        [c['depth'] for c in noxor]))
    rng = random.Random(20261600 + 1000 * k + rep)
    twin, scramble = [], []
    for c in cand:
        if c['xor']:
            t = dict(c)
            t['e'], _ = flip_first_leaf(c['e'])
            twin.append(rescore(t, base, ee, acorr, k))
            s = dict(c)
            s['e'] = SCRAMBLES[rng.randrange(len(SCRAMBLES))](
                c['e'])
            scramble.append(rescore(s, base, ee, acorr, k))
        else:
            twin.append(c)
            scramble.append(c)
    dup = cand + [dict(c, seq=c['seq'] + 10 ** 9)
                  for c in cand if c['xor']]
    variants = {'BASE': (cand, 0.0), 'X1_NOXOR': (noxor, 0.0),
                'X1_TWIN': (twin, 0.0),
                'X2_SCRAMBLE': (scramble, 0.0),
                'X3_DUP': (dup, 0.0),
                'X3_BONUS': (cand, 0.02)}
    for cond, (cc, bonus) in variants.items():
        picks = select(cc, bonus_xor=bonus)
        res['conds'][cond] = {}
        for sel, (c, score, fb) in picks.items():
            m = metrics_truth(c['e'], d, 'xor')
            m['score'] = float(score)
            m['fallback'] = float(fb)
            res['conds'][cond][sel] = m
    # --- intervencije istine: novi search ---
    for cond, truth in (('X4_XNOR', 'xnor'), ('X5_AND', 'and')):
        dv, envv = datasets[truth], envsets[truth]
        candv, _gen, _b, _e, _a = build_candidates(k, dv, envv)
        picks = select(candv)
        res['conds'][cond] = {}
        for sel, (c, score, fb) in picks.items():
            m = metrics_truth(c['e'], dv, truth)
            m['score'] = float(score)
            m['fallback'] = float(fb)
            res['conds'][cond][sel] = m
        res[cond + '_n_xor_cand'] = sum(c['xor'] for c in candv)
        res[cond + '_n_equiv_cand'] = sum(
            equiv_truth(c['e'], truth) for c in candv)
    return res


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0
               for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def boot_ci(vals, rng, B=10000):
    a = np.array(vals, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)),
            float(np.percentile(bm, 97.5))]


def boot_p(vals, rng, B=10000):
    """Dvostrani bootstrap p za sredinu=0 (centrirano)."""
    a = np.array(vals, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1) - a.mean()
    return float((np.abs(bm) >= abs(a.mean())).mean())


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


def analyze(k, reps, rng):
    gen = sum(r['generated'] for r in reps)
    assert gen == REPL[k]['gen'], gen
    for sel in PRIMARY:
        rows = [r['conds']['BASE'][sel] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               int(sum(x['equiv'] for x in rows)))
        assert got == REPL[k][sel], (sel, got)
    print(f"\n=== k={k} BEAM={BEAMS[k]} generated {gen} "
          f"replikacije OK ===")
    print(f"kandidata/ponavljanje "
          f"{np.mean([r['n_cand'] for r in reps]):.0f}, "
          f"XOR kandidata {np.mean([r['n_xor_cand'] for r in reps]):.2f}, "
          f"pool size {np.mean([r['pool_size_mean'] for r in reps]):.3f}"
          f"->{np.mean([r['pool_size_mean_noxor'] for r in reps]):.3f} "
          f"depth {np.mean([r['pool_depth_mean'] for r in reps]):.3f}"
          f"->{np.mean([r['pool_depth_mean_noxor'] for r in reps]):.3f} "
          f"(bez XOR)")
    out = {'k': k, 'generated': gen, 'conds': {}}
    base_cf = {sel: [r['conds']['BASE'][sel]['cf'] for r in reps]
               for sel in SELECTORS + ['REL_B_W75']}
    for cond in CONDS:
        out['conds'][cond] = {}
        for sel in SELECTORS + ['REL_B_W75']:
            rows = [r['conds'][cond][sel] for r in reps]
            cf = [x['cf'] for x in rows]
            delta = [a - b for a, b in zip(cf, base_cf[sel])]
            s = {
                'cf': float(np.mean(cf)),
                'cf_ci': boot_ci(cf, rng),
                'equiv_n': int(sum(x['equiv'] for x in rows)),
                'xor_share': float(np.mean([x['xor'] for x in rows])),
                'size': float(np.mean([x['size'] for x in rows])),
                'depth': float(np.mean([x['depth'] for x in rows])),
                'auc': auc([-x['score'] for x in rows],
                           [x['equiv'] for x in rows]),
                'delta_cf': float(np.mean(delta)),
                'delta_ci': boot_ci(delta, rng),
                'delta_p': boot_p(delta, rng),
                'fallback_n': int(sum(x.get('fallback', 0) for x in rows)),
                'tr': float(np.mean(cf) /
                            np.mean(base_cf[sel])),
            }
            out['conds'][cond][sel] = s
            print(f"{cond:<12} {sel:<11} CF {s['cf']:.3f} "
                  f"ekviv {s['equiv_n']:3d} XORudio "
                  f"{s['xor_share']:.3f} size {s['size']:.2f} "
                  f"depth {s['depth']:.2f} AUC "
                  f"{s['auc'] if s['auc'] is None else round(s['auc'], 3)} "
                  f"dCF {s['delta_cf']:+.3f} "
                  f"CI[{s['delta_ci'][0]:+.3f},{s['delta_ci'][1]:+.3f}] "
                  f"TR {s['tr']:.3f}")
    for cond in ('X4_XNOR', 'X5_AND'):
        print(f"{cond}: XOR kandidata u poolu "
              f"{np.mean([r[cond + '_n_xor_cand'] for r in reps]):.2f}, "
              f"ekviv-istini kandidata "
              f"{np.mean([r[cond + '_n_equiv_cand'] for r in reps]):.2f}")
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('CT-2 XOR essentiality, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon'
          + (' [QUICK 2]' if quick else ''), flush=True)
    results = {}
    for k in ks:
        datasets = {t: gen_data_truth(k, t) for t in TRUTHS}
        # provjera CRN: xor varijanta == gen_data
        ref = gen_data(k)
        assert all(datasets['xor'][i]['ym'] == ref[i]['ym']
                   and datasets['xor'][i]['lit'] == ref[i]['lit']
                   for i in range(REPS)), 'CRN odstupanje'
        envsets = {t: gen_env_truth(k, t) for t in TRUTHS}
        ref_env = ID.gen_envs_grid(k)
        assert all(envsets['xor'][i][ID.name(67.5)][1] ==
                   ref_env[i][ID.name(67.5)][1]
                   for i in range(REPS)), 'env CRN odstupanje'
        n = 2 if quick else REPS
        args = [(k, rep,
                 {t: datasets[t][rep] for t in TRUTHS},
                 {t: envsets[t][rep] for t in TRUTHS})
                for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, r['generated'], r['n_cand'],
                      r['n_xor_cand'],
                      {c: round(r['conds'][c]['REL_B']['cf'], 3)
                       for c in CONDS})
            continue
        cache = f'{HERE}/cache_ct2_k{k}.json'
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
        rng = np.random.default_rng(20261600 + k)
        results[k] = analyze(k, reps, rng)
    if quick:
        return
    # Holm primarna obitelj
    fam = [(k, cond, sel) for k in (8, 16)
           for cond in ('X1_NOXOR', 'X1_TWIN', 'X2_SCRAMBLE',
                        'X3_DUP', 'X4_XNOR')
           for sel in PRIMARY]
    padj = holm([results[k]['conds'][c][s]['delta_p']
                 for k, c, s in fam])
    for (k, c, s), pa in zip(fam, padj):
        results[k]['conds'][c][s]['delta_p_holm'] = pa
    print('\nHolm primarna obitelj (20):')
    for (k, c, s), pa in zip(fam, padj):
        print(f'  k{k} {c:<12} {s:<11} p_adj {pa:.4f}')
    # presuda po kriterijima
    def S(k, cond, sel):
        return results[k]['conds'][cond][sel]
    nec = all(S(k, 'X1_NOXOR', s)['delta_cf'] <= -0.20
              and S(k, 'X1_NOXOR', s)['delta_ci'][1] < 0
              for k in (8, 16) for s in PRIMARY)
    topo_free = all(S(k, 'X2_SCRAMBLE', s)['delta_cf'] >= -0.05
                    for k in (8, 16) for s in PRIMARY)
    persists = all(S(k, 'X4_XNOR', s)['xor_share'] >= 0.50
                   and S(k, 'X4_XNOR', s)['equiv_n'] / REPS <= 0.50
                   for k in (8, 16) for s in PRIMARY)
    follows = all(
        S(k, 'X4_XNOR', s)['equiv_n'] / REPS >=
        S(k, 'BASE', s)['equiv_n'] / REPS - 0.10
        and S(k, 'X4_XNOR', s)['xor_share'] <= 0.10
        for k in (8, 16) for s in PRIMARY)
    topo_bites = {s: all(S(k, 'X2_SCRAMBLE', s)['delta_cf']
                         <= -0.20 for k in (8, 16))
                  for s in SELECTORS}
    print(f'\nnuznost(a)={nec} topologija-nebitna(b)={topo_free} '
          f'ustraje-protiv-istine(c)={persists} '
          f'prati-istinu={follows} topologija-boli={topo_bites}')
    if nec and topo_free and persists:
        verdict = ('XOR JEZGRA PODRZANA: nuzan, topologija '
                   'nebitna, motiv ustraje protiv XNOR istine')
    elif follows:
        verdict = ('XOR POSLJEDICA ISTINE: motiv prati istinu '
                   '(XNOR istina -> XNOR vodje), nije jezgra '
                   'neovisna o istini; nuznost u poolu je '
                   'tautologija uklanjanja tocnih kandidata')
    else:
        verdict = 'MJESOVITO: vidi brojke po uvjetima'
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print(verdict)
    json.dump({'results': results, 'verdict': verdict,
               'nec': nec, 'topo_free': topo_free,
               'persists': persists, 'follows': follows,
               'topo_bites': topo_bites},
              open(f'{HERE}/rezultati_ct2_xor_essentiality.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
