#!/usr/bin/env python3
"""
CT-3 Grammar Shift Test - STVARNO, PRIJEDLOG, nije kanon.
2026-12-16. Nastavak CT-2: XOR motiv posljedica je istine
(XNOR/AND vodje prate istinu, XOR udio 0.000). Predlozeni
sljedeci test iz CT-2 izvjestaja: okolina s 3 uzrocne
varijable i drukcijom gramatikom gdje minimalni motiv nije
binarna funkcija para, svjeza ponavljanja + CORR os.
Pitanje CT-3: prezivljava li selekcijska klasa (REL_B,
X7_CORRPEN) promjenu gramatike/istine na 3 uzrocne
varijable, i gdje puca - generacija (pool ne sadrzi
ekvivalent) ili selekcija (pool sadrzi, selektor ne bira)?

OPERACIONALIZACIJA ZAKLJUCANA PRIJE POKRETANJA:
 Aparat isti kao CT-2: 200 ponavljanja po k, k=8 BEAM=128
 / k=16 BEAM=512, CORR=4 (svaka uzrocna varijabla u
 okolini B okrece se s p=0.04 nakon sto je oznaka
 izracunata iz neokrenutih uzrocnih), primarno W67.5
 (mamci u okolini B slazu se s oznakom 67.5%). Search:
 isti beam search (ROUNDS=3, score errA+0.008*size,
 dedup po maski, min-size reprezentanti beam maski =
 kandidati, allrep kao CT-1/CT-2), generaliziran na
 n_vars = n_uzrocnih + k. Za BASE se koristi izvorni
 AB.search_state i izvorni generatori (replikacija);
 generalizirani search provjerava se na BASE podacima
 (rep 0, oba k: isti generated, isti broj kandidata,
 isti odabiri) prije punog pokretanja.
 Uvjeti istine:
  BASE       XOR x0^x1, 2 uzrocne, izvorni CRN seedovi
             20261224 (podaci) / 20261226 (okolina B).
             Replikacijsko sidro prema CT-2.
  PARITY3    x0^x1^x2
  MAJORITY3  vecina(x0,x1,x2)
  ANDOR3     (x0&x1)|x2
 Nove istine: 3 uzrocne varijable x0,x1,x2 (indeksi
 0,1,2), k mamaca indeksi 3..3+k-1. SVJEZI seedovi:
 podaci 20761224, okolina B 20761226, tj. offset +500000
 prema CT-2 seedovima; ti seedovi nisu koristenji ni u
 jednom ranijem testu (provjereno grepom). Isti svjezi
 CRN za sve tri nove istine: ista izvlacenja uzrocnih
 varijabli, uniformi mamaca, suma i flipova; razlikuje
 se samo oznaka lab = istina(x0,x1,x2). k=8 i k=16 nisu
 upareni (broj izvlacenja mamaca ovisi o k, kao izvorno).
 Spur/mamci analogno aparatu: svaki mamac kopira OZNAKU
 lab (ne uzrocne varijable): u treningu i 'before'
 testu slaze se s lab s p=0.9, u 'after' testu p=0.1
 (preokret okoline), u okolini B p=0.675 (W67.5).
 Trening n=160, sum oznake 0.05; before/after n=500,
 ciste oznake; okolina B n=80, sum oznake 0.05, flip
 uzrocnih 0.04 (CORR=4). Ekvivalencija: izraz nad
 {x0,x1,x2} cija tablica istine na svih 8 ulaza jest
 istina uvjeta; izraz koji koristi mamca nije
 ekvivalentan (kao CT-2 definicija). generated: search
 je tijekom trajektorije razmatrao ekvivalentan izraz
 (maska == clean i ekvivalentan). pool_equiv: pool
 kandidata (beam maske, min-size reprezentanti) sadrzi
 barem jedan ekvivalentan kandidat - to je prilika
 selekcije; uvjetne stope racunaju se uvjetno na
 pool_equiv, generated se prijavljuje odvojeno.
 Selektori: REL_B (argmin errB/2) i X7_CORRPEN
 (errA+0.10*corrpen) primarno; X1_SPARSE2 (errA,
 nvar<=2; prior 2 varijable iz XOR gramatike, ocekivano
 puca - poanta provjere dizajnerova priora), SPARSE3
 (errA, nvar<=3; kontrola naknadnog ugadjanja priora na
 novu gramatiku), MDL (errA+0.008*size) dijagnosticki.
 Fallback na cijeli pool ako dopusteni skup prazan,
 prijavljuje se.
 Metrike po uvjetu/selektoru/k: CF (Acc_after/
 Acc_before), ekviv bezuvjetno (n/200) i uvjetno na
 pool_equiv, generated n, pool_equiv n, broj
 ekvivalentnih kandidata, size/nvar vodje, udio vodja
 koje koriste mamca, AUC(-score vodje -> ekviv).
 Headline Delta: Delta_cond = uvjetna ekviv stopa nove
 istine minus uvjetna ekviv stopa BASE (isti selektor,
 isti k), dvouzoracki bootstrap CI95 i p (10000,
 percentilni: p=2*min(P(Delta*<=0),P(Delta*>=0))),
 Holm korekcija primarne obitelji REL_B/X7 x 3 istine
 x 2 k = 12; celija s pool_equiv_n=0 nema Delta i
 iskljucuje se iz obitelji (pravilo unaprijed). Delta
 prema BASE nije uparena (BASE izvorni CRN, nove istine
 svjezi CRN) - dvouzoracki bootstrap to odrazava.
 Sekundarno: Delta CF prema BASE (dvouzoracki CI; CF
 usporedba medju istinama nije cista jer se bazna stopa
 razlikuje: parity3/majority3 0.5, andor3 0.625) i
 upareni Delta CF unutar istine SPARSE3-X1_SPARSE2,
 X7-X1, REL_B-X1 (isti repovi, bootstrap CI).
KRITERIJI PRIJE POKRETANJA:
 Replikacija BASE tocna (odstupanje = stani i prijavi):
  generated 196/197; REL_B CF/ekviv 0.846/167 (k8) i
  0.651/128 (k16); X7 0.990/196 i 0.994/197.
 GENERACIJSKI ZID (truth,k): pool_equiv_n < 100/200.
  Tamo selekcija nije testirana; pad je nalaz o
  generaciji/gramatici/searchu, ne o selektorima.
  Uvjetna stopa prijavljuje se, ali ne ulazi u presudu
  o prezivljavanju klase.
 KLASA PREZIVLJAVA PROMJENU GRAMATIKE (selekcija) ako
  za svaku (istinu,k) bez generacijskog zida vrijedi
  Delta_cond >= -0.15 za OBA primarna selektora
  (REL_B i X7). Inace selekcijska klasa ne prezivljava
  (ili prezivljava djelomicno - prijavljuje se po
  celijama).
 PRIOR-OVISNOST: X1_SPARSE2 ekviv = 0 na novim istinama
  strukturno je nuzno (nijedna od tri istine nije
  funkcija 2 varijable) - to samo po sebi nije nalaz,
  nego provjera priora; informativan je CF jaz:
  upareni Delta CF (SPARSE3 - X1_SPARSE2) >= +0.10 uz
  CI donju granicu > 0, po (istini,k) bez zida.
 SPARSE3 OPORAVAK (kontrola ugadjanja priora):
  uvjetna ekviv stopa SPARSE3 >= uvjetna stopa X7
  - 0.15, po (istini,k) bez zida.
 Presuda je kombinacija: zid / prezivljavanje /
 prior / oporavak prijavljuju se odvojeno, ne jedna
 oznaka po svaku cijenu.
Ograde unaprijed: istine i gramatiku (AND/OR/NOT nad
literalima, ROUNDS=3, beam score) dao dizajner; X7
koeficijent 0.10 izbor dizajnera; beam raste s k
(128/512); jedna CORR os (CORR=4) i jedan W (67.5);
mamci kopiraju oznaku (dizajnerova konstrukcija spura);
gdje pool sadrzi ekvivalent radi se o selekciji, ne
generaciji; svjezi seedovi uklanjaju CRN preklapanje s
ranijim testovima, ali BASE usporedba time nije
uparena; 3 istine izbor su dizajnera, ne uzorak
gramatika.
"""
import json, os, random, sys
from functools import lru_cache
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
SELECTORS = ['REL_B', 'X7_CORRPEN', 'X1_SPARSE2',
             'SPARSE3', 'MDL']
PRIMARY = ['REL_B', 'X7_CORRPEN']
CONDS = ['BASE', 'PARITY3', 'MAJORITY3', 'ANDOR3']
REPL = {8: {'gen': 196, 'REL_B': (0.846, 167),
            'X7_CORRPEN': (0.990, 196)},
        16: {'gen': 197, 'REL_B': (0.651, 128),
             'X7_CORRPEN': (0.994, 197)}}
FRESH_OFFSET = 500000
SEED_DATA_FRESH = 20261224 + FRESH_OFFSET   # 20761224
SEED_ENV_FRESH = 20261226 + FRESH_OFFSET    # 20761226
TRUTHS3 = {
    'PARITY3': lambda x: x[0] ^ x[1] ^ x[2],
    'MAJORITY3': lambda x: 1 if sum(x) >= 2 else 0,
    'ANDOR3': lambda x: (x[0] & x[1]) | x[2],
}
TT3 = {name: tuple(f([(i >> j) & 1 for j in range(3)])
                   for i in range(8))
       for name, f in TRUTHS3.items()}
TT_BASE = tuple((a ^ c) for a in (0, 1) for c in (0, 1))


# ---------- generatori: nove istine, svjezi CRN ----------
def gen_data3(k, truth):
    """Analogno gen_data, 3 uzrocne, lab=truth(x0,x1,x2),
    mamci kopiraju lab. Svjezi seed, isti za sve istine."""
    f = TRUTHS3[truth]
    rng = random.Random(SEED_DATA_FRESH)
    spur = list(range(3, 3 + k))
    def gen(n, agree):
        X, y = [], []
        for _ in range(n):
            xc = [rng.randrange(2) for _ in range(3)]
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
        lit, ym, full = masks_of(Xtr, ytr, 3 + k)
        clean = 0
        for i, row in enumerate(Xtr):
            if f(row[:3]):
                clean |= 1 << i
        data.append({'lit': lit, 'ym': ym, 'full': full,
                     'clean': clean,
                     'before': masks_of(Xb, yb, 3 + k),
                     'after': masks_of(Xa, ya, 3 + k)})
    return data


def gen_env3(k, truth):
    """Okolina B W67.5, CORR=4: flip svake uzrocne p=0.04
    nakon oznake; mamci prate lab s p=0.675; sum 0.05.
    Svjezi seed, isti CRN za sve tri istine."""
    f = TRUTHS3[truth]
    rng = random.Random(SEED_ENV_FRESH)
    spur = list(range(3, 3 + k))
    out = []
    for _ in range(REPS):
        base = []
        for _ in range(80):
            xc = [rng.randrange(2) for _ in range(3)]
            lab = f(xc)
            u_spur = [rng.random() for _ in spur]
            u_noise = rng.random()
            u_flip = [rng.random() for _ in range(3)]
            base.append((xc, lab, u_spur, u_noise, u_flip))
        X, y = [], []
        for xc, lab, u_spur, u_noise, u_flip in base:
            x = list(xc) + [0] * k
            for j in range(3):
                if u_flip[j] < 0.04:
                    x[j] = 1 - x[j]
            for idx, j in enumerate(spur):
                x[j] = lab if u_spur[idx] < 0.675 else 1 - lab
            yy = 1 - lab if u_noise < M.LABEL_NOISE else lab
            X.append(x); y.append(yy)
        lit, ym, full = masks_of(X, y, 3 + k)
        out.append((lit, ym, full, 80))
    return out


# ---------- ekvivalencija ----------
def _vars_of(e, acc):
    if e[0] == 'lit':
        acc.add(e[1])
    elif e[0] == 'not':
        _vars_of(e[1], acc)
    else:
        _vars_of(e[1], acc); _vars_of(e[2], acc)
    return acc


def _ev(e, vals):
    if e[0] == 'lit':
        v = vals[e[1]]
        return 1 - v if e[2] else v
    if e[0] == 'not':
        return 1 - _ev(e[1], vals)
    if e[0] == 'and':
        return _ev(e[1], vals) & _ev(e[2], vals)
    return _ev(e[1], vals) | _ev(e[2], vals)


@lru_cache(maxsize=None)
def equiv_cond(e, cond):
    vs = _vars_of(e, set())
    if cond == 'BASE':
        if not vs <= {0, 1}:
            return False
        tt = tuple(_ev(e, {0: a, 1: c})
                   for a in (0, 1) for c in (0, 1))
        return tt == TT_BASE
    if not vs <= {0, 1, 2}:
        return False
    tt = tuple(_ev(e, {j: (i >> j) & 1 for j in range(3)})
               for i in range(8))
    return tt == TT3[cond]


def expr_size(e):
    if e[0] == 'lit':
        return 1
    if e[0] == 'not':
        return 1 + expr_size(e[1])
    return 1 + expr_size(e[1]) + expr_size(e[2])


# ---------- generalizirani search (ista logika) ----------
def search_state_gen(d, n_vars, beam, cond):
    """Tocna kopija AB.search_state logike, generalizirana:
    n_vars parametar, generated prema ekvivalenciji
    istine uvjeta. Za BASE mora dati identican rezultat
    kao AB.search_state (provjera u main)."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    literals = [('lit', v, neg) for v in range(n_vars)
                for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool, state = {}, {}
    evaluated = 0
    generated = False
    sp = AB.SIZE_PENALTY
    def consider(e, mask, sz):
        nonlocal evaluated, generated
        seq = evaluated
        evaluated += 1
        err_a = (mask ^ ym).bit_count() / M.N_TRAIN
        if mask == clean and not generated and equiv_cond(e, cond):
            generated = True
        st = state.get(mask)
        if st is None:
            state[mask] = [sz, {e: seq}]
        elif sz < st[0]:
            st[0] = sz; st[1] = {e: seq}
        elif sz == st[0] and e not in st[1]:
            st[1][e] = seq
        s = err_a + sp * sz
        cur = pool.get(mask)
        if cur is None or s < cur[0]:
            pool[mask] = (s, e, sz)
    for e, m in zip(literals, lit_masks):
        consider(e, m, 1)
    for _ in range(M.ROUNDS):
        beam_items = sorted(pool.items(),
                            key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz) for m, (s, e, sz) in beam_items]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        new = [(('not', e), (~m) & full, sz + 1)
               for e, m, sz in seeds]
        for i in range(len(seeds)):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, len(seeds)):
                e2, m2, s2 = seeds[j]
                new.append((('and', e1, e2), m1 & m2, s1 + s2 + 1))
                new.append((('or', e1, e2), m1 | m2, s1 + s2 + 1))
        for e, m, sz in new:
            consider(e, m, sz)
    return pool, state, generated, evaluated


# ---------- kandidati i selektori ----------
def build_candidates(k, d, env, cond, n_causal):
    n_vars = n_causal + k
    if cond == 'BASE':
        pool, state, generated, _ = AB.search_state(
            d, k, BEAMS[k])
    else:
        pool, state, generated, _ = search_state_gen(
            d, n_vars, BEAMS[k], cond)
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
        c['nvar'] = len(vs)
        c['uses_spur'] = any(v >= n_causal for v in vs)
        c['size'] = expr_size(e)
        c['errA'] = float(base.errA[c['mask_i']])
        c['errB'] = ee.err(e)
        c['corrpen'] = (float(np.mean([acorr[v] for v in vs]))
                        if vs else 0.0)
        c['equiv'] = equiv_cond(e, cond)
    return cand, generated


def select(cand):
    def pick(score_fn, allowed=lambda c: True):
        idx = [i for i, c in enumerate(cand) if allowed(c)]
        fallback = not idx
        if fallback:
            idx = list(range(len(cand)))
        j = min(idx, key=lambda i: (score_fn(cand[i]),
                                    cand[i]['seq']))
        return cand[j], score_fn(cand[j]), fallback
    return {
        'REL_B': pick(lambda c: c['errB'] / 2),
        'X7_CORRPEN': pick(
            lambda c: c['errA'] + 0.10 * c['corrpen']),
        'X1_SPARSE2': pick(lambda c: c['errA'],
                           lambda c: c['nvar'] <= 2),
        'SPARSE3': pick(lambda c: c['errA'],
                        lambda c: c['nvar'] <= 3),
        'MDL': pick(lambda c: c['errA'] + 0.008 * c['size']),
    }


def metrics(c, d, cond):
    lit_b, ym_b, full_b = d['before']
    lit_a, ym_a, full_a = d['after']
    pred_b = M.eval_mask(c['e'], lit_b, full_b)
    pred_a = M.eval_mask(c['e'], lit_a, full_a)
    ab = 1 - (pred_b ^ ym_b).bit_count() / M.N_TEST
    aa = 1 - (pred_a ^ ym_a).bit_count() / M.N_TEST
    return {'cf': aa / ab if ab else float('nan'),
            'aa': aa, 'ab': ab,
            'equiv': float(c['equiv']),
            'size': float(c['size']),
            'nvar': float(c['nvar']),
            'uses_spur': float(c['uses_spur'])}


def run_cond(k, d, env, cond, n_causal):
    cand, generated = build_candidates(k, d, env, cond,
                                       n_causal)
    picks = select(cand)
    out = {'generated': bool(generated),
           'pool_equiv': bool(any(c['equiv'] for c in cand)),
           'n_cand': len(cand),
           'n_equiv_cand': int(sum(c['equiv'] for c in cand)),
           'min_equiv_size': (min(c['size'] for c in cand
                                  if c['equiv'])
                              if any(c['equiv'] for c in cand)
                              else None),
           'sels': {}}
    for sel, (c, score, fb) in picks.items():
        m = metrics(c, d, cond)
        m['score'] = float(score)
        m['fallback'] = float(fb)
        out['sels'][sel] = m
    return out


def run_rep(args):
    k, rep, base_d, base_env, data3, env3 = args
    res = {'BASE': run_cond(k, base_d, base_env, 'BASE', 2)}
    for cond in TRUTHS3:
        res[cond] = run_cond(k, data3[cond], env3[cond],
                             cond, 3)
    return res


# ---------- statistika ----------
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


def boot_delta2(a_vals, b_vals, rng, B=10000):
    """Delta = mean(a)-mean(b), dvouzoracki bootstrap.
    Vraca (delta, CI95, percentilni p)."""
    a = np.array(a_vals, dtype=float)
    b = np.array(b_vals, dtype=float)
    ia = rng.integers(0, len(a), size=(B, len(a)))
    ib = rng.integers(0, len(b), size=(B, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    delta = float(a.mean() - b.mean())
    ci = [float(np.percentile(d, 2.5)),
          float(np.percentile(d, 97.5))]
    p = float(min(1.0, 2 * min((d <= 0).mean(),
                               (d >= 0).mean())))
    return delta, ci, p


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
    gen = sum(r['BASE']['generated'] for r in reps)
    assert gen == REPL[k]['gen'], ('BASE generated', gen)
    for sel in PRIMARY:
        rows = [r['BASE']['sels'][sel] for r in reps]
        got = (round(float(np.mean([x['cf'] for x in rows])), 3),
               int(sum(x['equiv'] for x in rows)))
        assert got == REPL[k][sel], ('BASE repl', sel, got)
    print(f"\n=== k={k} BEAM={BEAMS[k]} BASE generated {gen} "
          f"replikacije OK ===", flush=True)
    out = {'k': k, 'conds': {}}
    for cond in CONDS:
        pool_n = sum(r[cond]['pool_equiv'] for r in reps)
        gen_n = sum(r[cond]['generated'] for r in reps)
        out['conds'][cond] = {
            'generated_n': int(gen_n),
            'pool_equiv_n': int(pool_n),
            'n_cand_mean': float(np.mean(
                [r[cond]['n_cand'] for r in reps])),
            'n_equiv_cand_mean': float(np.mean(
                [r[cond]['n_equiv_cand'] for r in reps])),
            'sels': {}}
        print(f"-- {cond}: generated {gen_n}/{REPS} "
              f"pool_equiv {pool_n}/{REPS} kandidata "
              f"{out['conds'][cond]['n_cand_mean']:.0f} "
              f"ekviv-kandidata "
              f"{out['conds'][cond]['n_equiv_cand_mean']:.2f}")
        for sel in SELECTORS:
            rows = [r[cond]['sels'][sel] for r in reps]
            cond_rows = [r[cond]['sels'][sel] for r in reps
                         if r[cond]['pool_equiv']]
            cf = [x['cf'] for x in rows]
            s = {
                'cf': float(np.mean(cf)),
                'cf_ci': boot_ci(cf, rng),
                'equiv_n': int(sum(x['equiv'] for x in rows)),
                'equiv_cond_n': int(sum(
                    x['equiv'] for x in cond_rows)),
                'equiv_cond_rate': (
                    float(np.mean([x['equiv']
                                   for x in cond_rows]))
                    if cond_rows else None),
                'size': float(np.mean([x['size'] for x in rows])),
                'nvar': float(np.mean([x['nvar'] for x in rows])),
                'uses_spur': float(np.mean(
                    [x['uses_spur'] for x in rows])),
                'auc': auc([-x['score'] for x in rows],
                           [x['equiv'] for x in rows]),
                'fallback_n': int(sum(x['fallback']
                                      for x in rows)),
            }
            if cond != 'BASE':
                base_rows = [r['BASE']['sels'][sel]
                             for r in reps
                             if r['BASE']['pool_equiv']]
                if cond_rows:
                    dlt, ci, p = boot_delta2(
                        [x['equiv'] for x in cond_rows],
                        [x['equiv'] for x in base_rows], rng)
                    s['delta_cond'] = dlt
                    s['delta_cond_ci'] = ci
                    s['delta_cond_p'] = p
                else:
                    s['delta_cond'] = None
                    s['delta_cond_ci'] = None
                    s['delta_cond_p'] = None
                dcf, cicf, _ = boot_delta2(
                    cf, [r['BASE']['sels'][sel]['cf']
                         for r in reps], rng)
                s['delta_cf'] = dcf
                s['delta_cf_ci'] = cicf
                # upareni jaz prema X1_SPARSE2 unutar istine
                gap = [r[cond]['sels'][sel]['cf']
                       - r[cond]['sels']['X1_SPARSE2']['cf']
                       for r in reps]
                s['cf_gap_vs_x1'] = float(np.mean(gap))
                s['cf_gap_vs_x1_ci'] = boot_ci(gap, rng)
            out['conds'][cond]['sels'][sel] = s
            dc = (f"dCond {s['delta_cond']:+.3f} "
                  f"CI[{s['delta_cond_ci'][0]:+.3f},"
                  f"{s['delta_cond_ci'][1]:+.3f}]"
                  if s.get('delta_cond') is not None else
                  ('dCond n/a' if cond != 'BASE' else ''))
            print(f"{cond:<10} {sel:<11} CF {s['cf']:.3f} "
                  f"ekviv {s['equiv_n']:3d} uvj "
                  f"{s['equiv_cond_n']:3d}/{pool_n} "
                  f"({s['equiv_cond_rate'] if s['equiv_cond_rate'] is None else round(s['equiv_cond_rate'],3)}) "
                  f"size {s['size']:.1f} nvar {s['nvar']:.2f} "
                  f"spur {s['uses_spur']:.3f} {dc}")
    return out


def main():
    quick = '--quick' in sys.argv
    ks = [int(os.environ['ONLY_K'])] if os.environ.get('ONLY_K') \
        else [8, 16]
    print('CT-3 grammar shift, 200 ponavljanja po k, '
          'kriteriji prije pokretanja, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    results = {}
    for k in ks:
        base_data = gen_data(k)
        base_envs = [e[ID.name(67.5)]
                     for e in ID.gen_envs_grid(k)]
        data3 = {t: gen_data3(k, t) for t in TRUTHS3}
        env3 = {t: gen_env3(k, t) for t in TRUTHS3}
        # provjera generaliziranog searcha na BASE rep 0
        cand_ref, gen_ref = build_candidates(
            k, base_data[0], base_envs[0], 'BASE', 2)
        pool_g, state_g, gen_g, _ = search_state_gen(
            base_data[0], 2 + k, BEAMS[k], 'BASE')
        base_g = L6.Base(k, base_data[0], pool_g, state_g)
        n_cand_g = sum(len(L7.beam_reps(base_g)[i])
                       for i in base_g.beam_set)
        assert gen_g == gen_ref and n_cand_g == len(cand_ref), \
            ('generalizirani search odstupa', k, gen_g, gen_ref,
             n_cand_g, len(cand_ref))
        print(f'k={k}: generalizirani search == izvorni na '
              f'BASE rep0 (generated {gen_ref}, kandidata '
              f'{len(cand_ref)})', flush=True)
        n = 2 if quick else REPS
        args = [(k, rep, base_data[rep], base_envs[rep],
                 {t: data3[t][rep] for t in TRUTHS3},
                 {t: env3[t][rep] for t in TRUTHS3})
                for rep in range(n)]
        if quick:
            with Pool(2) as p:
                reps = p.map(run_rep, args)
            for r in reps:
                print(k, {c: (r[c]['generated'],
                              r[c]['pool_equiv'],
                              r[c]['n_cand'],
                              {s: round(r[c]['sels'][s]['cf'], 3)
                               for s in SELECTORS})
                          for c in CONDS})
            continue
        cache = f'{HERE}/cache_ct3_k{k}.json'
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
        rng = np.random.default_rng(20761600 + k)
        results[k] = analyze(k, reps, rng)
    if quick or len(results) < 2:
        return
    # Holm primarna obitelj (celije bez Delta iskljucene)
    fam = [(k, cond, sel) for k in (8, 16)
           for cond in TRUTHS3 for sel in PRIMARY
           if results[k]['conds'][cond]['sels'][sel]
           ['delta_cond_p'] is not None]
    padj = holm([results[k]['conds'][c]['sels'][s]
                 ['delta_cond_p'] for k, c, s in fam])
    for (k, c, s), pa in zip(fam, padj):
        results[k]['conds'][c]['sels'][s]['delta_cond_p_holm'] = pa
    print(f'\nHolm primarna obitelj ({len(fam)} od 12):')
    for (k, c, s), pa in zip(fam, padj):
        print(f'  k{k} {c:<10} {s:<11} p_adj {pa:.4f}')
    # presuda po kriterijima
    zid, preziv, prior, oporavak = {}, {}, {}, {}
    for k in (8, 16):
        for cond in TRUTHS3:
            pool_n = results[k]['conds'][cond]['pool_equiv_n']
            zid[(k, cond)] = pool_n < 100
            if not zid[(k, cond)]:
                preziv[(k, cond)] = all(
                    results[k]['conds'][cond]['sels'][s]
                    ['delta_cond'] >= -0.15 for s in PRIMARY)
                g = results[k]['conds'][cond]['sels']['SPARSE3']
                prior[(k, cond)] = (
                    results[k]['conds'][cond]['sels']
                    ['X1_SPARSE2']['equiv_n'] == 0
                    and g['cf_gap_vs_x1'] >= 0.10
                    and g['cf_gap_vs_x1_ci'][0] > 0)
                oporavak[(k, cond)] = (
                    g['equiv_cond_rate'] >=
                    results[k]['conds'][cond]['sels']
                    ['X7_CORRPEN']['equiv_cond_rate'] - 0.15)
    print('\n=== Presuda po kriterijima prije pokretanja ===')
    print('generacijski zid:', {f'k{k}/{c}': v
                                for (k, c), v in zid.items()})
    print('klasa prezivljava (bez zida):',
          {f'k{k}/{c}': v for (k, c), v in preziv.items()})
    print('prior-ovisnost (bez zida):',
          {f'k{k}/{c}': v for (k, c), v in prior.items()})
    print('SPARSE3 oporavak (bez zida):',
          {f'k{k}/{c}': v for (k, c), v in oporavak.items()})
    json.dump({'results': results,
               'zid': {f'k{k}/{c}': v for (k, c), v in zid.items()},
               'prezivljava': {f'k{k}/{c}': v
                               for (k, c), v in preziv.items()},
               'prior': {f'k{k}/{c}': v
                         for (k, c), v in prior.items()},
               'sparse3_oporavak': {f'k{k}/{c}': v for (k, c), v
                                    in oporavak.items()},
               'holm_family_n': len(fam)},
              open(f'{HERE}/rezultati_ct3_grammar_shift.json',
                   'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
