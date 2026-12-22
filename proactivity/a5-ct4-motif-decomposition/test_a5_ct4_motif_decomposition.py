#!/usr/bin/env python3
"""
CT-4 Semantic Motif Decomposition - STVARNO, PRIJEDLOG, nije kanon.
2026-12-16. Nastavak CT-3 (Copilot AR135): REL_B pada na
ANDOR3, X7 prezivljava, PARITY3/MAJORITY3 generacijski zid.
Pitanje: je li X7 uspjesan zbog XOR komponente ili zbog
semanticke kompozicije (XOR+AND/OR), i koji minimalni
semanticki motiv prezivljava kroz istine?

OPERACIONALIZACIJA ZAKLJUCANA PRIJE POKRETANJA:
 Aparat isti kao CT-2/CT-3: 200 ponavljanja po k, k=8
 BEAM=128 / k=16 BEAM=512, CORR=4, W67.5, beam search
 ROUNDS=3 score errA+0.008*size, min-size reprezentanti
 beam maski = kandidati. Ista data/CRN kao CT-2 (2
 uzrocne, seedovi 20261224/20261226) i CT-3 (3 uzrocne,
 svjezi seedovi 20761224/20761226); nije svjeza potvrda.
 Isti CRN unutar obitelji (2var / 3var): ista izvlacenja,
 razlikuje se samo oznaka lab=istina(uzrocne). Mamci
 kopiraju lab (train/before p=0.9, after p=0.1, B
 p=0.675), flip uzrocnih u B p=0.04 nakon oznake.
 Istine (faktorska dekompozicija komponenti):
  XOR2     x0^x1              cisti XOR (interakcija)
  AND2     x0&x1              AND bez XOR-a, monotono
  ANDOR3   (x0&x1)|x2         AND+OR kompozicija, bez XOR-a
  XORAND3  (x0^x1)&x2         XOR+AND kompozicija
  XOROR3   (x0^x1)|x2         XOR+OR kompozicija
  PARITY3  x0^x1^x2           cisti XOR3 (poznati zid CT-3)
 Za svaku istinu racuna se Walsh-Fourier dekompozicija
 +-1 tablice istine nad uzrocima: energija stupnja
 1/2/3 (bez konstante) - semanticki profil komponenti
 (stupanj 2 = parna interakcija/XOR-like, stupanj 1 =
 glavni efekti AND/OR tipa). To je profil ISTINE, ne
 nalaz o selektoru; sluzi kao x-os dekompozicije.
 Selektori primarno REL_B (argmin errB/2) i X7_CORRPEN
 (errA+0.10*corrpen); top REL_X sekundarno X5_NVAR03
 (errA+0.03*nvar) i X1_SPARSE2 (errA, nvar<=2).
 Dekompozicija vodja (uspjesnih=ekvivalentnih i svih):
 operatori AND/OR/NOT cvorovi, negirani literali, root
 operator, tocni uzrocni skup, svi uzrocni prisutni,
 koristenje mamca, size/nvar.
 Kontrafaktualne restrikcije poola (REL_B/X7):
  NO_NEG  bez negiranih literala i bez NOT cvorova
  NO_AND  bez AND cvorova; NO_OR bez OR cvorova
  ROOT_AND / ROOT_OR samo taj root operator
 Za svaku: pool_equiv pod restrikcijom, CF, ekviv,
 upareni Delta ekviv/CF prema ALL. Ako restrikcija
 ukloni sve ekvivalentne kandidate, to je sintakticka
 nuznost gramatike (tautologija realizacije), ne
 selektorski efekt; selektorski efekt komponente
 postoji samo ako pool pod restrikcijom i dalje sadrzi
 ekvivalent u >=100/200, a uvjetna ekviv stopa padne.
 Dekompozicija X7 mehanizma: ERRA_ONLY (argmin errA),
 CORR_ONLY (argmin corrpen), X7_PERM (corrpen
 permutiran medju kandidatima, deterministicki RNG po
 rep/istini/k). Doprinos corrpen = upareni Delta ekviv
 X7-ERRA_ONLY i X7-X7_PERM.
 Metrike: generated, pool_equiv, CF, ekviv bezuvjetno
 i uvjetno na pool_equiv, Delta_cond prema XOR2
 (dvouzoracki bootstrap CI95/p, 10000; 2var i 3var
 obitelji imaju razlicit CRN pa se ne uparuje preko
 obitelji), Holm primarna obitelj X7 Delta_cond
 5 istina x 2 k = 10, celije sa zidom (pool<100)
 iskljucene po pravilu unaprijed.
KRITERIJI PRIJE POKRETANJA:
 Replikacija tocna ili stani: XOR2 generated 196/197,
  REL_B 0.846/167 i 0.651/128, X7 0.990/196 i
  0.994/197; AND2 REL_B ekviv 96/51, X7 162/111
  (CT-2); ANDOR3 pool 151/150, REL_B ekviv 104/52,
  X7 149/150; PARITY3 pool 0/0 (CT-3).
 GENERACIJSKI ZID: pool_equiv < 100/200; selekcija
  tamo nije testirana, celija ne ulazi u presudu o
  motivu (samo u nalaz o generaciji).
 X7 OPCE-SEMANTICKI (ne XOR-specifican) ako za obje
  ne-XOR istine bez zida (AND2, ANDOR3) Delta_cond
  prema XOR2 >= -0.15 na oba k.
 X7 XOR-SPECIFICAN ako za obje ne-XOR istine bez zida
  Delta_cond <= -0.30 na oba k.
 Inace: DJELOMICNO / ovisno o istini-k.
 XOR-KOMPOZICIJA prezivljava ako XORAND3 i XOROR3
  bez zida imaju X7 Delta_cond >= -0.15 na oba k;
  ako su zid, to je generacijski nalaz, ne selekcijski.
 KOMPONENTA NUZNA (sintakticki): NO_NEG/NO_AND/NO_OR
  pool_equiv_restricted = 0 (ili <100) uz pool ALL
  >=100. KOMPONENTA SELEKTORSKI NUZNA: pool pod
  restrikcijom >=100, a upareni Delta ekviv <= -0.20
  uz CI gornju < 0, oba k, za X7 (REL_B sekundarno).
 CORRPEN NOSI X7: Delta ekviv X7-ERRA_ONLY >= +0.10
  i X7-X7_PERM >= +0.10, CI donje > 0, na istinama
  bez zida (prijavljuje se po istini/k, ne agregat).
 Presuda je kombinacija, ne jedna oznaka po svaku
 cijenu; Fourier profil i operatorski udio vodja
 opisni su (ekvivalentan vodja po definiciji realizira
 istinu, pa je dio dekompozicije tautologija - to se
 izricito prijavljuje).
Ograde unaprijed: istine/gramatiku dao dizajner; ista
data/CRN kao CT-2/CT-3 (nije svjeza potvrda); beam
raste s k; jedna CORR os i jedan W; mamci kopiraju
oznaku; pool sadrzi ekvivalent = selekcija, ne
generacija; restrikcije i pragovi izbori dizajnera;
6 istina izbor dizajnera, ne uzorak gramatika.
"""
import json, os, random, sys
from functools import lru_cache
from itertools import combinations
import numpy as np
from multiprocessing import Pool
for _p in ('a5-ct3-grammar-shift', 'a5-li7-sufficiency',
           'a5-li6-minimal', 'a5-identity-rc',
           'a5-ablation-w675-w85', 'a5-coverage-scaling',
           'a5-adversarial', 'a5-q-gate'):
    sys.path.insert(0, f'/home/hatch/workspace/proactivity/{_p}')
import test_a5_ct3_grammar_shift as CT3
import test_a5_li7_sufficiency as L7
import test_a5_li6_minimal as L6
import test_a5_adversarial_izvan_xor as M
from test_a5_coverage_scaling import masks_of
from test_a5_q_gate import BEAMS

REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
TRUTHS = {
    'XOR2': (2, lambda x: x[0] ^ x[1]),
    'AND2': (2, lambda x: x[0] & x[1]),
    'ANDOR3': (3, lambda x: (x[0] & x[1]) | x[2]),
    'XORAND3': (3, lambda x: (x[0] ^ x[1]) & x[2]),
    'XOROR3': (3, lambda x: (x[0] ^ x[1]) | x[2]),
    'PARITY3': (3, lambda x: x[0] ^ x[1] ^ x[2]),
}
CONDS = list(TRUTHS)
SELECTORS = ['REL_B', 'X7_CORRPEN', 'X5_NVAR03', 'X1_SPARSE2']
RESTRICT = ['NO_NEG', 'NO_AND', 'NO_OR', 'ROOT_AND', 'ROOT_OR']
MECH = ['ERRA_ONLY', 'CORR_ONLY', 'X7_PERM']
SEEDS = {2: (20261224, 20261226), 3: (20761224, 20761226)}
TT = {}
for _name, (_nc, _f) in TRUTHS.items():
    TT[_name] = tuple(_f([(i >> j) & 1 for j in range(_nc)])
                      for i in range(2 ** _nc))
REPL = {8: {'gen': 196, 'REL_B': (0.846, 167),
            'X7_CORRPEN': (0.990, 196), 'AND2_REL': 96,
            'AND2_X7': 162, 'ANDOR3_pool': 151,
            'ANDOR3_REL': 104, 'ANDOR3_X7': 149},
        16: {'gen': 197, 'REL_B': (0.651, 128),
             'X7_CORRPEN': (0.994, 197), 'AND2_REL': 51,
             'AND2_X7': 111, 'ANDOR3_pool': 150,
             'ANDOR3_REL': 52, 'ANDOR3_X7': 150}}


def fourier_profile(cond):
    nc, f = TRUTHS[cond]
    vals = np.array([1 - 2 * f([(i >> j) & 1
                                 for j in range(nc)])
                     for i in range(2 ** nc)], dtype=float)
    energy = {d: 0.0 for d in range(nc + 1)}
    for r in range(nc + 1):
        for S in combinations(range(nc), r):
            chi = np.array([(-1) ** sum((i >> j) & 1
                                         for j in S)
                            for i in range(2 ** nc)],
                           dtype=float)
            coef = float(np.mean(vals * chi))
            energy[r] += coef ** 2
    tot = sum(v for d, v in energy.items() if d > 0)
    return {f'E{d}': (energy[d] / tot if tot else 0.0)
            for d in range(1, nc + 1)}


# ---------- generatori (isti CRN kao CT-2/CT-3) ----------
def gen_data_n(k, cond):
    nc, f = TRUTHS[cond]
    rng = random.Random(SEEDS[nc][0])
    spur = list(range(nc, nc + k))
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            xc = [rng.randrange(2) for _ in range(nc)]
            x = xc + [0] * k
            lab = f(xc)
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
    data = []
    for Xtr, ytr, Xb, yb, Xa, ya in raw:
        lit, ym, full = masks_of(Xtr, ytr, nc + k)
        clean = 0
        for i, row in enumerate(Xtr):
            if f(row[:nc]):
                clean |= 1 << i
        data.append({'lit': lit, 'ym': ym, 'full': full,
                     'clean': clean,
                     'before': masks_of(Xb, yb, nc + k),
                     'after': masks_of(Xa, ya, nc + k)})
    return data


def gen_env_n(k, cond):
    nc, f = TRUTHS[cond]
    rng = random.Random(SEEDS[nc][1])
    spur = list(range(nc, nc + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            xc = [rng.randrange(2) for _ in range(nc)]
            lab = f(xc)
            u_spur = [rng.random() for _ in spur]
            u_noise = rng.random()
            u_flip = [rng.random() for _ in range(nc)]
            base.append((xc, lab, u_spur, u_noise, u_flip))
        X, y = [], []
        for xc, lab, u_spur, u_noise, u_flip in base:
            x = list(xc) + [0] * k
            for j in range(nc):
                if u_flip[j] < 0.04:
                    x[j] = 1 - x[j]
            for idx, j in enumerate(spur):
                x[j] = lab if u_spur[idx] < 0.675 else 1 - lab
            yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
            X.append(x); y.append(yy)
        lit, ym, full = masks_of(X, y, nc + k)
        out.append((lit, ym, full, 80))
    return out


@lru_cache(maxsize=None)
def equiv_cond(e, cond):
    nc, _ = TRUTHS[cond]
    vs = CT3._vars_of(e, set())
    if not vs <= set(range(nc)):
        return False
    tt = tuple(CT3._ev(e, {j: (i >> j) & 1
                            for j in range(nc)})
               for i in range(2 ** nc))
    return tt == TT[cond]


def expr_feats(e):
    f = {'n_and': 0, 'n_or': 0, 'n_not': 0, 'n_neg_lit': 0,
         'n_lit': 0}
    def walk(x):
        if x[0] == 'lit':
            f['n_lit'] += 1
            f['n_neg_lit'] += int(bool(x[2]))
        elif x[0] == 'not':
            f['n_not'] += 1
            walk(x[1])
        else:
            f['n_and' if x[0] == 'and' else 'n_or'] += 1
            walk(x[1]); walk(x[2])
    walk(e)
    f['root'] = e[0]
    return f


def build_candidates(k, d, env, cond):
    nc, _ = TRUTHS[cond]
    n_vars = nc + k
    # generalizirani search s ekvivalencijom ove istine:
    # CT3.search_state_gen koristi CT3.equiv_cond; privremeno
    # zamijeni mapiranje istina na nase (ista logika searcha).
    orig = CT3.equiv_cond
    CT3.equiv_cond = lambda e, c: equiv_cond(e, cond)
    try:
        pool, state, generated, _ = CT3.search_state_gen(
            d, n_vars, BEAMS[k], cond)
    finally:
        CT3.equiv_cond = orig
    base = L6.Base(k, d, pool, state)
    breps = L7.beam_reps(base)
    cand = []
    for i in sorted(base.beam_set):
        for e, s in breps[i]:
            cand.append({'mask_i': i, 'e': e, 'seq': s})
    lit, ym = d['lit'], d['ym']
    n = M.N_TRAIN
    py = ym.bit_count() / n
    acorr = []
    for v in range(n_vars):
        px = lit[v].bit_count() / n
        pxy = (lit[v] & ym).bit_count() / n
        den = (px * (1 - px) * py * (1 - py)) ** 0.5
        acorr.append(abs((pxy - px * py) / den) if den else 0.0)
    ee = L7.EnvErr(env)
    for c in cand:
        e = c['e']
        vm = base.varmask(e)
        vs = [v for v in range(n_vars) if (vm >> v) & 1]
        c['vars'] = vs
        c['nvar'] = len(vs)
        c['uses_spur'] = any(v >= nc for v in vs)
        c['size'] = CT3.expr_size(e)
        c['errA'] = float(base.errA[c['mask_i']])
        c['errB'] = ee.err(e)
        c['corrpen'] = (float(np.mean([acorr[v] for v in vs]))
                        if vs else 0.0)
        c['equiv'] = equiv_cond(e, cond)
        c.update(expr_feats(e))
    return cand, generated


def pick(cand, score_fn, allowed=lambda c: True):
    idx = [i for i, c in enumerate(cand) if allowed(c)]
    fb = not idx
    if fb:
        idx = list(range(len(cand)))
    j = min(idx, key=lambda i: (score_fn(cand[i]),
                                cand[i]['seq']))
    return cand[j], float(score_fn(cand[j])), fb


SCORES = {
    'REL_B': lambda c: c['errB'] / 2,
    'X7_CORRPEN': lambda c: c['errA'] + 0.10 * c['corrpen'],
    'X5_NVAR03': lambda c: c['errA'] + 0.03 * c['nvar'],
    'X1_SPARSE2': lambda c: c['errA'],
    'ERRA_ONLY': lambda c: c['errA'],
    'CORR_ONLY': lambda c: c['corrpen'],
}
ALLOWED = {
    'ALL': lambda c: True,
    'NO_NEG': lambda c: c['n_neg_lit'] == 0 and c['n_not'] == 0,
    'NO_AND': lambda c: c['n_and'] == 0,
    'NO_OR': lambda c: c['n_or'] == 0,
    'ROOT_AND': lambda c: c['root'] == 'and',
    'ROOT_OR': lambda c: c['root'] == 'or',
}


def metrics(c, d, cond, score, fb):
    nc, _ = TRUTHS[cond]
    lit_b, ym_b, full_b = d['before']
    lit_a, ym_a, full_a = d['after']
    pred_b = M.eval_mask(c['e'], lit_b, full_b)
    pred_a = M.eval_mask(c['e'], lit_a, full_a)
    ab = 1 - (pred_b ^ ym_b).bit_count() / M.N_TEST
    aa = 1 - (pred_a ^ ym_a).bit_count() / M.N_TEST
    return {'cf': aa / ab if ab else float('nan'),
            'equiv': float(c['equiv']), 'score': score,
            'fallback': float(fb),
            'size': float(c['size']), 'nvar': float(c['nvar']),
            'uses_spur': float(c['uses_spur']),
            'exact_causal': float(set(c['vars']) ==
                                  set(range(nc))),
            'all_causal': float(set(range(nc)) <=
                                set(c['vars'])),
            'n_and': float(c['n_and']), 'n_or': float(c['n_or']),
            'n_not': float(c['n_not']),
            'n_neg_lit': float(c['n_neg_lit']),
            'root_and': float(c['root'] == 'and'),
            'root_or': float(c['root'] == 'or')}


def run_cond(k, rep, d, env, cond):
    cand, generated = build_candidates(k, d, env, cond)
    out = {'generated': bool(generated),
           'pool_equiv': bool(any(c['equiv'] for c in cand)),
           'n_cand': len(cand),
           'n_equiv_cand': int(sum(c['equiv'] for c in cand)),
           'sels': {}, 'restrict': {}, 'mech': {}}
    for sel in SELECTORS:
        allow = (lambda c: c['nvar'] <= 2) \
            if sel == 'X1_SPARSE2' else ALLOWED['ALL']
        c, s, fb = pick(cand, SCORES[sel], allow)
        out['sels'][sel] = metrics(c, d, cond, s, fb)
    for rname in RESTRICT:
        allow = ALLOWED[rname]
        sub = [c for c in cand if allow(c)]
        out['restrict'][rname] = {
            'pool_equiv': bool(any(c['equiv'] for c in sub)),
            'n_cand': len(sub), 'sels': {}}
        for sel in ('REL_B', 'X7_CORRPEN'):
            c, s, fb = pick(cand, SCORES[sel], allow)
            out['restrict'][rname]['sels'][sel] = \
                metrics(c, d, cond, s, fb)
    # mehanizam X7
    for mname in ('ERRA_ONLY', 'CORR_ONLY'):
        c, s, fb = pick(cand, SCORES[mname])
        out['mech'][mname] = metrics(c, d, cond, s, fb)
    rng = random.Random(991000 + 1000 * k + 17 * rep +
                        CONDS.index(cond))
    perm = [c['corrpen'] for c in cand]
    rng.shuffle(perm)
    pmap = {id(c): p for c, p in zip(cand, perm)}
    c, s, fb = pick(cand,
                    lambda c: c['errA'] + 0.10 * pmap[id(c)])
    out['mech']['X7_PERM'] = metrics(c, d, cond, s, fb)
    return out


def run_rep(args):
    k, rep, data, envs = args
    return {cond: run_cond(k, rep, data[cond], envs[cond], cond)
            for cond in CONDS}


def boot_ci(vals, rng, B=10000):
    a = np.array(vals, dtype=float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bm = a[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)),
            float(np.percentile(bm, 97.5))]


def boot_delta2(a_vals, b_vals, rng, B=10000):
    a = np.array(a_vals, dtype=float)
    b = np.array(b_vals, dtype=float)
    ia = rng.integers(0, len(a), size=(B, len(a)))
    ib = rng.integers(0, len(b), size=(B, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return (float(a.mean() - b.mean()),
            [float(np.percentile(d, 2.5)),
             float(np.percentile(d, 97.5))],
            float(min(1.0, 2 * min((d <= 0).mean(),
                                   (d >= 0).mean()))))


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


def summarize(rows, rng):
    cf = [x['cf'] for x in rows]
    return {'cf': float(np.mean(cf)), 'cf_ci': boot_ci(cf, rng),
            'equiv_n': int(sum(x['equiv'] for x in rows)),
            'uses_spur': float(np.mean(
                [x['uses_spur'] for x in rows]))}


def analyze(k, reps, rng):
    # replikacije
    gen = sum(r['XOR2']['generated'] for r in reps)
    assert gen == REPL[k]['gen'], ('XOR2 gen', gen)
    for sel in ('REL_B', 'X7_CORRPEN'):
        rows = [r['XOR2']['sels'][sel] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               int(sum(x['equiv'] for x in rows)))
        assert got == REPL[k][sel], ('XOR2 repl', sel, got)
    assert int(sum(r['AND2']['sels']['REL_B']['equiv']
                   for r in reps)) == REPL[k]['AND2_REL']
    assert int(sum(r['AND2']['sels']['X7_CORRPEN']['equiv']
                   for r in reps)) == REPL[k]['AND2_X7']
    assert sum(r['ANDOR3']['pool_equiv']
               for r in reps) == REPL[k]['ANDOR3_pool']
    assert int(sum(r['ANDOR3']['sels']['REL_B']['equiv']
                   for r in reps)) == REPL[k]['ANDOR3_REL']
    assert int(sum(r['ANDOR3']['sels']['X7_CORRPEN']['equiv']
                   for r in reps)) == REPL[k]['ANDOR3_X7']
    assert sum(r['PARITY3']['pool_equiv'] for r in reps) == 0
    print(f"\n=== k={k} BEAM={BEAMS[k]} replikacije OK ===",
          flush=True)
    out = {'k': k, 'conds': {}}
    base_cond = {}
    for sel in SELECTORS:
        rows = [r['XOR2']['sels'][sel] for r in reps
                if r['XOR2']['pool_equiv']]
        base_cond[sel] = [x['equiv'] for x in rows]
    for cond in CONDS:
        pool_n = sum(r[cond]['pool_equiv'] for r in reps)
        gen_n = sum(r[cond]['generated'] for r in reps)
        co = {'generated_n': int(gen_n),
              'pool_equiv_n': int(pool_n),
              'fourier': fourier_profile(cond),
              'n_equiv_cand_mean': float(np.mean(
                  [r[cond]['n_equiv_cand'] for r in reps])),
              'sels': {}, 'restrict': {}, 'mech': {}}
        print(f"-- {cond} Fourier {co['fourier']} generated "
              f"{gen_n} pool {pool_n}")
        for sel in SELECTORS:
            rows = [r[cond]['sels'][sel] for r in reps]
            crows = [r[cond]['sels'][sel] for r in reps
                     if r[cond]['pool_equiv']]
            s = summarize(rows, rng)
            s['equiv_cond_rate'] = (
                float(np.mean([x['equiv'] for x in crows]))
                if crows else None)
            # dekompozicija vodja: svi i uspjesni
            for tag, subset in (('all', rows),
                                ('succ', [x for x in rows
                                          if x['equiv']])):
                s[f'leader_{tag}_n'] = len(subset)
                for feat in ('n_and', 'n_or', 'n_not',
                             'n_neg_lit', 'root_and', 'root_or',
                             'exact_causal', 'all_causal',
                             'size', 'nvar'):
                    s[f'leader_{tag}_{feat}'] = (
                        float(np.mean([x[feat] for x in subset]))
                        if subset else None)
            if cond != 'XOR2' and crows:
                dlt, ci, p = boot_delta2(
                    [x['equiv'] for x in crows],
                    base_cond[sel], rng)
                s['delta_cond'] = dlt
                s['delta_cond_ci'] = ci
                s['delta_cond_p'] = p
            co['sels'][sel] = s
            dc = (f"dCond {s['delta_cond']:+.3f} "
                  f"CI[{s['delta_cond_ci'][0]:+.3f},"
                  f"{s['delta_cond_ci'][1]:+.3f}]"
                  if 'delta_cond' in s else '')
            print(f"{cond:<9} {sel:<11} CF {s['cf']:.3f} "
                  f"ekviv {s['equiv_n']:3d} uvj "
                  f"{s['equiv_cond_rate'] if s['equiv_cond_rate'] is None else round(s['equiv_cond_rate'],3)} "
                  f"spur {s['uses_spur']:.3f} {dc} | succ "
                  f"AND {s['leader_succ_n_and']} OR "
                  f"{s['leader_succ_n_or']} neg "
                  f"{s['leader_succ_n_neg_lit']}")
        for rname in RESTRICT:
            rpool = sum(r[cond]['restrict'][rname]['pool_equiv']
                        for r in reps)
            ro = {'pool_equiv_n': int(rpool), 'sels': {}}
            for sel in ('REL_B', 'X7_CORRPEN'):
                rows = [r[cond]['restrict'][rname]['sels'][sel]
                        for r in reps]
                s = summarize(rows, rng)
                deq = [r[cond]['restrict'][rname]['sels'][sel]
                       ['equiv'] - r[cond]['sels'][sel]['equiv']
                       for r in reps]
                dcf = [r[cond]['restrict'][rname]['sels'][sel]
                       ['cf'] - r[cond]['sels'][sel]['cf']
                       for r in reps]
                s['delta_equiv'] = float(np.mean(deq))
                s['delta_equiv_ci'] = boot_ci(deq, rng)
                s['delta_cf'] = float(np.mean(dcf))
                s['delta_cf_ci'] = boot_ci(dcf, rng)
                # uvjetno na restrikcijski pool
                crows = [r[cond]['restrict'][rname]['sels'][sel]
                         for r in reps
                         if r[cond]['restrict'][rname]
                         ['pool_equiv']]
                s['equiv_cond_rate_restr'] = (
                    float(np.mean([x['equiv'] for x in crows]))
                    if crows else None)
                ro['sels'][sel] = s
            co['restrict'][rname] = ro
            print(f"  {cond:<9} {rname:<9} pool {rpool:3d} "
                  f"X7 ekviv {ro['sels']['X7_CORRPEN']['equiv_n']:3d} "
                  f"dEq {ro['sels']['X7_CORRPEN']['delta_equiv']:+.3f} "
                  f"REL ekviv {ro['sels']['REL_B']['equiv_n']:3d} "
                  f"dEq {ro['sels']['REL_B']['delta_equiv']:+.3f}")
        for mname in MECH:
            rows = [r[cond]['mech'][mname] for r in reps]
            s = summarize(rows, rng)
            deq = [r[cond]['sels']['X7_CORRPEN']['equiv']
                   - r[cond]['mech'][mname]['equiv']
                   for r in reps]
            s['x7_minus_mech_equiv'] = float(np.mean(deq))
            s['x7_minus_mech_equiv_ci'] = boot_ci(deq, rng)
            co['mech'][mname] = s
            print(f"  {cond:<9} {mname:<10} CF {s['cf']:.3f} "
                  f"ekviv {s['equiv_n']:3d} X7-mech dEq "
                  f"{s['x7_minus_mech_equiv']:+.3f} "
                  f"CI[{s['x7_minus_mech_equiv_ci'][0]:+.3f},"
                  f"{s['x7_minus_mech_equiv_ci'][1]:+.3f}]")
        out['conds'][cond] = co
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('CT-4 motif decomposition, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    print('Fourier profili:',
          {c: fourier_profile(c) for c in CONDS}, flush=True)
    results = {}
    for k in ks:
        data = {c: gen_data_n(k, c) for c in CONDS}
        envs = {c: gen_env_n(k, c) for c in CONDS}
        n = 2 if quick else REPS
        args = [(k, rep, {c: data[c][rep] for c in CONDS},
                 {c: envs[c][rep] for c in CONDS})
                for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, {c: (r[c]['generated'],
                              r[c]['pool_equiv'],
                              {s: (round(r[c]['sels'][s]['cf'], 3),
                                   r[c]['sels'][s]['equiv'])
                               for s in SELECTORS})
                          for c in CONDS})
            continue
        cache = f'{HERE}/cache_ct4_k{k}.json'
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
        rng = np.random.default_rng(20861600 + k)
        results[k] = analyze(k, reps, rng)
    if quick or len(results) < 2:
        return
    fam = [(k, c) for k in (8, 16) for c in CONDS[1:]
           if results[k]['conds'][c]['pool_equiv_n'] >= 100]
    padj = holm([results[k]['conds'][c]['sels']['X7_CORRPEN']
                 ['delta_cond_p'] for k, c in fam])
    for (k, c), pa in zip(fam, padj):
        results[k]['conds'][c]['sels']['X7_CORRPEN'][
            'delta_cond_p_holm'] = pa
    print(f'\nHolm primarna obitelj X7 dCond ({len(fam)} od 10):')
    for (k, c), pa in zip(fam, padj):
        print(f'  k{k} {c:<9} p_adj {pa:.4f}')
    # presuda
    zid = {(k, c): results[k]['conds'][c]['pool_equiv_n'] < 100
           for k in (8, 16) for c in CONDS}
    def dcond(k, c, sel='X7_CORRPEN'):
        return results[k]['conds'][c]['sels'][sel].get('delta_cond')
    nonxor = ['AND2', 'ANDOR3']
    general = all(not zid[(k, c)] and dcond(k, c) >= -0.15
                  for k in (8, 16) for c in nonxor)
    xorspec = all(not zid[(k, c)] and dcond(k, c) <= -0.30
                  for k in (8, 16) for c in nonxor)
    xorcomp = all(not zid[(k, c)] and dcond(k, c) >= -0.15
                  for k in (8, 16)
                  for c in ('XORAND3', 'XOROR3'))
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print('zid:', {f'k{k}/{c}': v for (k, c), v in zid.items()
                   if v})
    print('X7 opce-semanticki:', general,
          '| X7 XOR-specifican:', xorspec,
          '| XOR-kompozicija prezivljava:', xorcomp)
    for c in CONDS:
        for rname in RESTRICT:
            pools = [results[k]['conds'][c]['restrict'][rname]
                     ['pool_equiv_n'] for k in (8, 16)]
            deqs = [results[k]['conds'][c]['restrict'][rname]
                    ['sels']['X7_CORRPEN']['delta_equiv']
                    for k in (8, 16)]
            cis = [results[k]['conds'][c]['restrict'][rname]
                   ['sels']['X7_CORRPEN']['delta_equiv_ci']
                   for k in (8, 16)]
            synt = all(p < 100 for p in pools) and \
                all(not zid[(k, c)] for k in (8, 16))
            selnec = all(p >= 100 for p in pools) and \
                all(d <= -0.20 for d in deqs) and \
                all(ci[1] < 0 for ci in cis)
            if synt or selnec:
                print(f'komponenta {c}/{rname}: sintakticki '
                      f'nuzna={synt} selektorski nuzna={selnec} '
                      f'pool={pools} dEq={deqs}')
    for c in CONDS:
        if any(zid[(k, c)] for k in (8, 16)):
            continue
        for mname in ('ERRA_ONLY', 'X7_PERM'):
            ds = [results[k]['conds'][c]['mech'][mname]
                  ['x7_minus_mech_equiv'] for k in (8, 16)]
            cis = [results[k]['conds'][c]['mech'][mname]
                   ['x7_minus_mech_equiv_ci'] for k in (8, 16)]
            carries = all(d >= 0.10 for d in ds) and \
                all(ci[0] > 0 for ci in cis)
            print(f'corrpen nosi {c} vs {mname}: {carries} '
                  f'd={ds}')
    json.dump({'results': results,
               'zid': {f'k{k}/{c}': v for (k, c), v in zid.items()},
               'x7_general': general, 'x7_xor_specific': xorspec,
               'xor_composition_survives': xorcomp,
               'holm_family_n': len(fam)},
              open(f'{HERE}/rezultati_ct4_motif_decomposition.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
