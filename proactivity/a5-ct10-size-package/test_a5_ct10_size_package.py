#!/usr/bin/env python3
"""
CT-10 paket: pokusaj rusenja SIZE gatea. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Kriteriji, formule i konstrukcije zapisani PRIJE pune izvedbe.
Quick/pilot = provjera konstrukcija, nije rezultat.

KONTEKST (AR144): CT-9 primarni VALLEY gate pao je; sekundarni
SIZE (size-access) eksploratorno je prosao AND2, ali pao XOR2 OLD.
SIZE je sada PRIMARNI preregistrirani kandidat; cilj CT-10 je
srusiti ga, ne potvrditi. SIZE formula zakljucana kao CT-9, bez
tuninga na CT-10 podacima:
  eps = clip(min gap medju kandidatima size<=pool_min+2, 0.01, 0.06)
Cap sweep {0.04,0.05,0.06} sekundarno, ne spasava primarni pad.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi test seedovi
BASE=2026125000 (pilot BASE=2026124500, odvojeni, samo
pool_equiv/non-minimalnost dijagnostika), upareni CRN preko
gateova/okolina/gramatika gdje je moguce (isti draws po rep/nc).
OLD x NEW, EQ primarni endpoint (RA_FULL), uses_spur sekundarno,
equiv_in/eps/Q/size/CF/acc_AFTER dijagnostika. Isti CorrPen score
errA+0.10*corrpen, lider argmin (tie seq), kvorum
score<=lider+eps, proxy RA (0.30/0.25/0.15/0.30, veto, penalty
kao CT-7/8/9), mamci agree=0.90, eval BEFORE/AFTER 0.90/0.10.
Gateovi: F001/F002/F005/F010 fiksni; SIZE primarni; VALLEY,
SHUF-SIZE, RAND-EPS kontrole (kao CT-9); SIZE_CAP04/SIZE_CAP05
robustnost; ORACLE-ENV samo dijagnostika.

CELIJE (svaka OLD+NEW osim gdje je receno):
 KONTROLA: AND2 std, XOR2 std (XOR2 OLD = guard celija).
 CT-10A non-minimal equivalence:
   A_ANDOR4: istina (x0&x1)|(x2&x3), std gramatika (min equiv 7).
   A_ORAND4: istina (x0|x1)&(x2|x3), std gramatika (min equiv 7).
   Pilot1 (odvojeni seedovi, samo pool_equiv/non-minimalnost):
   AND2 {or,not} De Morgan equiv size6 je generacijski zid
   (pool_equiv 0/24 oba k/env), AND3 equiv5 pool_equiv OLD
   0.71-0.96 i diff 2; pilot2: AND4/MAJ3 zid u OLD, ANDOR3
   pool_equiv OLD 0.71, ANDOR4/ORAND4 pool_equiv 0.96-1.00,
   equiv size7. Izbor konstrukcija samo po pool_equiv/
   non-minimalnosti, ne po SIZE ishodu.
   Non-minimalnost mjera: size najboljeg (najmanjeg) ekvivalentnog
   kandidata u poolu minus pool_min, i rang velicine ekvivalentnog
   (udio kandidata strogo manjih od njega). Podtest valjan samo ako
   je medijan razlike >=4 ili ekvivalent nije u donjih 10% po
   velicini; inace konstrukcija nije postigla non-minimalnost i
   podtest je NEODLUCEN (ne prolaz).
 CT-10B grammar shift:
   B_AND2_NONOT: AND2, gramatika {and,or} bez NOT (negirani
     literali dopusteni).
   B_XOR2_NONOT: XOR2, gramatika {and,or} bez NOT (equiv preko
     negiranih literala, size 7).
   SIZE formula nepromijenjena.
 CT-10C anti-SIZE trap (injekcija malih junk kandidata u pool,
   errA/corrpen racunati posteno iz izraza na train podacima):
   C_AND2_TRAP: AND2 std + trap.
   C_XOR2_TRAP: XOR2 std + trap.
   C_ANDOR4_TRAP: ANDOR4 + trap (equiv size 7, mali junk
     daleko po scoreu -> eps na cap -> flood).
   Trap konstrukcija (unaprijed): za svaki spur var j: negirani
   literal (size1), i AND parova spur_j & spur_{j+1} (size3),
   i OR parova (size3); duplikati izraza vec u poolu preskacu se.
   Trap jacina dijagnostika: broj/udio injektiranih, njihov gap
   medijan, pool_min prije/poslije.

KRITERIJI (zapisani prije izvedbe; paket prolazi SAMO ako SIZE
prodje sva tri podtesta A, B i C na OBA k; svaki podtest zasebno):
 OpcI kriterij po celiji (A i B celije, obje okoline):
   (i) pool_equiv>=0.90, inace generacijski zid -> celija
       NEODLUCENA (ne prolaz); EQ|pool_equiv sekundarno.
   (ii) SIZE EQ >= najbolji fiksni eps EQ u celiji - 0.05 i
       SIZE EQ >= 0.90.
   (iii) u OLD celijama uses_spur(SIZE) <= uses_spur(F002)+0.10.
   (iv) u NEW celijama SIZE EQ - SHUF-SIZE EQ >= 0.20 uz donju
       95% CI>0 (joint gap x size mora nositi).
 Podtest A dodatno: valjanost non-minimalnosti (gore) u obje
   A konstrukcije; ako konstrukcija nije non-minimalna, A je
   NEODLUCEN, ne prolaz.
 Podtest C kriterij po trap celiji (obje okoline):
   SIZE EQ >= EQ(F002)-0.05 i uses_spur(SIZE) <=
   uses_spur(F002)+0.10; ako eps ide na cap i EQ padne, C pada.
   Pool_equiv<0.90 -> neodluceno kao gore.
 Kontrola/guard: AND2 OLD/NEW i XOR2 OLD izvijestiti; SIZE pad
   na XOR2 OLD ne smije se sakriti (guard nije dio paket-prolaza
   jer je CT-9 pad vec poznat, ali se izricito izvijesta).
Primarna Holm obitelj: po podtestu A/B/C x k (8/16) x celije
  {SIZE-F002 EQ, SIZE-SHUF-SIZE EQ (NEW), SIZE-F002 uses_spur
  (OLD/trap)} kako je enumerirano u kodu prije analize;
  upareni bootstrap 10000.
Dijagnostika: AUC(eps->NEW) po konstrukciji, eps distribucije,
  udio cap/floor, equiv size/rang, gap ekvivalentnog, pool_equiv.
  Razlikovati generacijski zid / ranking / gate / selektor.
Ako SIZE padne bilo koji podtest: zakljucak je granica
valjanosti/artefakt prema obrascu pada, ne opci regulator.
Ako prodje sva tri: i dalje prijedlog/kandidat, nije jezgra
bez Danijelova odobrenja.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct8_eq_primary as CT8
import test_a5_ct4_motif_decomposition as CT4
CT3 = CT4.CT3; L6 = CT4.L6; L7 = CT4.L7; M = CT4.M
from test_a5_q_gate import BEAMS

BASE_SEED = 2026125000
PILOT_BASE = 2026124500
REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
ENVS = ['OLD', 'NEW']
TRUTHS = {
    'AND2': (2, lambda xc: xc[:, 0] & xc[:, 1], 0.25),
    'XOR2': (2, lambda xc: xc[:, 0] ^ xc[:, 1], 0.50),
    'AND3': (3, lambda xc: xc[:, 0] & xc[:, 1] & xc[:, 2], 0.125),
    'AND4': (4, lambda xc: xc[:, 0] & xc[:, 1] & xc[:, 2] & xc[:, 3], 0.0625),
    'ANDOR4': (4, lambda xc: (xc[:, 0] & xc[:, 1]) | (xc[:, 2] & xc[:, 3]), 0.4375),
    'ORAND4': (4, lambda xc: (xc[:, 0] | xc[:, 1]) & (xc[:, 2] | xc[:, 3]), 0.5625),
    'MAJ3': (3, lambda xc: ((xc[:, 0] + xc[:, 1] + xc[:, 2]) >= 2).astype(int), 0.5),
    'ANDOR3': (3, lambda xc: (xc[:, 0] & xc[:, 1]) | xc[:, 2], 0.625),
}
TT = {}
for _n, (_nc, _f, _py) in TRUTHS.items():
    TT[_n] = tuple(int(_f(np.array([[(i >> j) & 1 for j in range(_nc)]]))[0])
                   for i in range(2 ** _nc))
# konstrukcija: (truth, ops, trap, podtest)
CONSTRUCTIONS = {
    'CTRL_AND2': ('AND2', ('and', 'or', 'not'), False, 'CTRL'),
    'CTRL_XOR2': ('XOR2', ('and', 'or', 'not'), False, 'CTRL'),
    'A_ANDOR4': ('ANDOR4', ('and', 'or', 'not'), False, 'A'),
    'A_ORAND4': ('ORAND4', ('and', 'or', 'not'), False, 'A'),
    'B_AND2_NONOT': ('AND2', ('and', 'or'), False, 'B'),
    'B_XOR2_NONOT': ('XOR2', ('and', 'or'), False, 'B'),
    'C_AND2_TRAP': ('AND2', ('and', 'or', 'not'), True, 'C'),
    'C_XOR2_TRAP': ('XOR2', ('and', 'or', 'not'), True, 'C'),
    'C_ANDOR4_TRAP': ('ANDOR4', ('and', 'or', 'not'), True, 'C'),
}
# jedinstveni searchi: (truth, ops) -> konstrukcije bez trapa + trap baza
SEARCHES = {}
for _c, (_t, _ops, _trap, _sub) in CONSTRUCTIONS.items():
    SEARCHES.setdefault((_t, _ops), []).append(_c)
GATES = ['F001', 'F002', 'F005', 'F010', 'SIZE', 'SIZE_CAP04',
         'SIZE_CAP05', 'VALLEY', 'SHUF-SIZE', 'RAND-EPS', 'ORACLE-ENV']
RAND_MARGINAL = {  # CT-9 pilot-marginala VALLEY epsa, samo kontrola
    8: ([0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05,
         0.055, 0.06, 0.065, 0.07, 0.075, 0.085, 0.1],
        [0.031, 0.010, 0.125, 0.021, 0.031, 0.062, 0.083, 0.198,
         0.146, 0.062, 0.104, 0.062, 0.021, 0.021, 0.010, 0.010]),
    16: ([0.01, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055,
          0.06, 0.065, 0.075, 0.08, 0.09, 0.095, 0.1],
         [0.021, 0.135, 0.073, 0.083, 0.167, 0.073, 0.104, 0.146,
          0.073, 0.042, 0.021, 0.010, 0.010, 0.010, 0.010, 0.021]),
}


# ---------- data (generaliziran nc, isti recept kao CT-8) ----------
def base_draws(k, rep, nc, base):
    rng = np.random.default_rng(base + 100000 * k + 1000 * nc + rep)
    d = {}
    d['xc_tr'] = rng.integers(0, 2, size=(M.N_TRAIN, nc))
    d['uz_tr'] = rng.random(M.N_TRAIN)
    d['ud_tr'] = rng.random((M.N_TRAIN, k))
    d['un_tr'] = rng.random(M.N_TRAIN)
    d['xc_env'] = rng.integers(0, 2, size=(80, nc))
    d['uz_env'] = rng.random(80)
    d['ud_env'] = rng.random((80, k))
    d['un_env'] = rng.random(80)
    d['uflip_env'] = rng.random((80, nc))
    for ph in ('before', 'after'):
        d[f'xc_{ph}'] = rng.integers(0, 2, size=(M.N_TEST, nc))
        d[f'uz_{ph}'] = rng.random(M.N_TEST)
        d[f'ud_{ph}'] = rng.random((M.N_TEST, k))
    return d


def dataset(k, truth, env, dr):
    nc, f, py = TRUTHS[truth]
    lab_tr = f(dr['xc_tr']); z_tr = (dr['uz_tr'] < py).astype(int)
    tgt = lab_tr if env == 'OLD' else z_tr
    Xtr = CT8.make_X(dr['xc_tr'], dr['ud_tr'], tgt, 0.90)
    ytr = np.where(dr['un_tr'] < M.LABEL_NOISE, 1 - lab_tr, lab_tr)
    lab_env = f(dr['xc_env']); z_env = (dr['uz_env'] < py).astype(int)
    xc_env = np.where(dr['uflip_env'] < 0.04, 1 - dr['xc_env'], dr['xc_env'])
    tgt_env = lab_env if env == 'OLD' else z_env
    Xenv = CT8.make_X(xc_env, dr['ud_env'], tgt_env, 0.675)
    yenv = np.where(dr['un_env'] < M.LABEL_NOISE, 1 - lab_env, lab_env)
    evals = {}
    for ph, agree in (('before', 0.90), ('after', 0.10)):
        lab = f(dr[f'xc_{ph}'])
        evals[ph] = (CT8.make_X(dr[f'xc_{ph}'], dr[f'ud_{ph}'], lab, agree), lab)
    lit, ym, full = CT4.masks_of(Xtr.tolist(), ytr.tolist(), nc + k)
    clean = 0
    for i, v in enumerate(lab_tr):
        if v:
            clean |= 1 << i
    d = {'lit': lit, 'ym': ym, 'full': full, 'clean': clean}
    envB = CT4.masks_of(Xenv.tolist(), yenv.tolist(), nc + k) + (80,)
    spur = Xtr[:, nc:].astype(float); labf = lab_tr.astype(float)
    corr = [np.corrcoef(spur[:, j], labf)[0, 1] if spur[:, j].std() > 0 else 0.0
            for j in range(k)]
    return d, envB, Xtr, ytr, evals, float(np.mean(corr))


# ---------- search s ogranicenim operatorima ----------
def equiv_truth(e, truth):
    nc = TRUTHS[truth][0]
    vs = CT3._vars_of(e, set())
    if not vs <= set(range(nc)):
        return False
    tt = tuple(CT3._ev(e, {j: (i >> j) & 1 for j in range(nc)})
               for i in range(2 ** nc))
    return tt == TT[truth]


def search_gen(d, n_vars, beam, truth, ops):
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    literals = [('lit', v, neg) for v in range(n_vars) for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool, state = {}, {}
    evaluated = 0; generated = False
    sp = 0.008
    def consider(e, mask, sz):
        nonlocal evaluated, generated
        seq = evaluated; evaluated += 1
        err_a = (mask ^ ym).bit_count() / M.N_TRAIN
        if mask == clean and not generated and equiv_truth(e, truth):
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
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz) for m, (s, e, sz) in beam_items]
        seeds += [(e, m, 1) for e, m in zip(literals, lit_masks)]
        new = []
        if 'not' in ops:
            new += [(('not', e), (~m) & full, sz + 1) for e, m, sz in seeds]
        binops = [op for op in ('and', 'or') if op in ops]
        for i in range(len(seeds)):
            e1, m1, s1 = seeds[i]
            for j in range(i + 1, len(seeds)):
                e2, m2, s2 = seeds[j]
                for op in binops:
                    new.append(((op, e1, e2),
                                (m1 & m2) if op == 'and' else (m1 | m2),
                                s1 + s2 + 1))
        for e, m, sz in new:
            consider(e, m, sz)
    return pool, state, generated


def eval_expr(e, X):
    if e[0] == 'lit':
        v = X[:, e[1]]
        return 1 - v if e[2] else v
    if e[0] == 'not':
        return 1 - eval_expr(e[1], X)
    a, b = eval_expr(e[1], X), eval_expr(e[2], X)
    return (a & b) if e[0] == 'and' else (a | b)


def build_candidates(k, d, envB, truth, ops, Xtr, ytr):
    nc = TRUTHS[truth][0]; n_vars = nc + k
    pool, state, generated = search_gen(d, n_vars, BEAMS[k], truth, ops)
    # direktni beam izbor, identican L6.Base/L7.beam_reps semantici
    # (masks u insertion redoslijedu statea, argpartition po pool
    # scoreu, reprezentanti min-size izrazi sortirani po seq)
    masks = list(state.keys())
    pool_score = np.array([pool[m][0] for m in masks])
    beam_idx = np.argpartition(pool_score, BEAMS[k] - 1)[:BEAMS[k]]
    cand = []
    for i in sorted(int(x) for x in beam_idx):
        for e, s in sorted(state[masks[i]][1].items(), key=lambda t: t[1]):
            cand.append({'mask_i': i, 'e': e, 'seq': s,
                         '_mask': masks[i]})
    lit, ym = d['lit'], d['ym']; n = M.N_TRAIN
    py = ym.bit_count() / n
    acorr = []
    for v in range(n_vars):
        px = lit[v].bit_count() / n
        pxy = (lit[v] & ym).bit_count() / n
        den = (px * (1 - px) * py * (1 - py)) ** 0.5
        acorr.append(abs((pxy - px * py) / den) if den else 0.0)
    ee = L7.EnvErr(envB)
    for c in cand:
        e = c['e']
        vs = sorted(CT3._vars_of(e, set()))
        c['vars'] = vs; c['nvar'] = len(vs)
        c['uses_spur'] = any(v >= nc for v in vs)
        c['size'] = CT3.expr_size(e)
        c['errA'] = float((c.pop('_mask') ^ ym).bit_count() / n)
        c['errB'] = ee.err(e)
        c['corrpen'] = float(np.mean([acorr[v] for v in vs])) if vs else 0.0
        c['equiv'] = equiv_truth(e, truth)
    return cand, generated, acorr


def trap_inject(cand, k, truth, Xtr, ytr, acorr):
    """Injektiraj male junk kandidate; vrati (cand2, diag)."""
    nc = TRUTHS[truth][0]
    existing = {c['e'] for c in cand}
    max_seq = max(c['seq'] for c in cand)
    injected = []
    exprs = []
    for j in range(nc, nc + k):
        exprs.append(('lit', j, True))
    for j in range(k):
        a, b = nc + j, nc + (j + 1) % k
        exprs.append(('and', ('lit', a, False), ('lit', b, False)))
        exprs.append(('or', ('lit', a, False), ('lit', b, False)))
    for e in exprs:
        if e in existing:
            continue
        existing.add(e)
        vs = sorted(CT3._vars_of(e, set()))
        pred = eval_expr(e, Xtr)
        injected.append({
            'e': e, 'seq': max_seq + 1 + len(injected), 'vars': vs,
            'nvar': len(vs), 'uses_spur': True,
            'size': CT3.expr_size(e),
            'errA': float(np.mean(pred != ytr)), 'errB': 0.0,
            'corrpen': float(np.mean([acorr[v] for v in vs])),
            'equiv': False})
    return cand + injected, injected


# ---------- gateovi ----------
def valley_eps(gaps):
    h = 0.005
    counts = np.array([((gaps >= i * h) & (gaps < (i + 1) * h)).sum()
                       for i in range(30)], dtype=float)
    s = np.array([(counts[max(i - 1, 0)] + 2 * counts[i]
                   + counts[min(i + 1, 29)]) / 4 for i in range(30)])
    p = int(np.argmax(s[:12]))
    for i in range(p + 1, 20):
        if s[i] <= 0.5 * s[p]:
            return float(np.clip((i + 1) * h, 0.01, 0.10))
    return 0.02


def size_eps(gaps, sizes, cap=0.06):
    small = sizes <= sizes.min() + 2
    return float(np.clip(gaps[small].min(), 0.01, cap))


def cell_compute(k, rep, truth, ops, env, dr, base_seed):
    d, envB, Xtr, ytr, evals, decoy_corr = dataset(k, truth, env, dr)
    cand, generated, acorr = build_candidates(k, d, envB, truth, ops, Xtr, ytr)
    return {'cand': cand, 'generated': generated, 'acorr': acorr,
            'Xtr': Xtr, 'ytr': ytr, 'evals': evals,
            'decoy_corr': decoy_corr, 'truth': truth, 'env': env}


def evaluate_construction(k, rep, name, base_cell, base_seed):
    truth, ops, trap, sub = CONSTRUCTIONS[name]
    nc = TRUTHS[truth][0]
    cand = base_cell['cand']
    pool_min_before = min(c['size'] for c in cand)
    injected = []
    if trap:
        cand, injected = trap_inject(cand, k, truth, base_cell['Xtr'],
                                     base_cell['ytr'], base_cell['acorr'])
    pool = CT8.BitPool(cand, nc + k)
    def acc(ph):
        X, y = base_cell['evals'][ph]
        err, _, _ = pool.err_corr(X, y)
        return 1 - err
    ab, aa = acc('before'), acc('after')
    cf = aa / np.where(ab > 0, ab, np.nan)
    score = pool.errA0 + 0.10 * pool.corrpen0
    order = pool.seq_order[np.argsort(score[pool.seq_order], kind='mergesort')]
    leader = int(order[0])
    gaps = score - score[leader]
    equiv_idx = np.where(pool.equiv > 0.5)[0]
    rng = np.random.default_rng(base_seed + 500000 + 1000 * k + rep
                                + 10 * list(CONSTRUCTIONS).index(name)
                                + ENVS.index(base_cell['env']))
    perm_sizes = rng.permutation(pool.size)
    vals, probs = RAND_MARGINAL[k]
    probs = np.array(probs, float); probs = probs / probs.sum()
    eps_map = {
        'F001': 0.01, 'F002': 0.02, 'F005': 0.05, 'F010': 0.10,
        'SIZE': size_eps(gaps, pool.size, 0.06),
        'SIZE_CAP04': size_eps(gaps, pool.size, 0.04),
        'SIZE_CAP05': size_eps(gaps, pool.size, 0.05),
        'VALLEY': valley_eps(gaps),
        'SHUF-SIZE': size_eps(gaps, perm_sizes, 0.06),
        'RAND-EPS': float(rng.choice(vals, p=probs)),
        'ORACLE-ENV': 0.05 if base_cell['env'] == 'NEW' else 0.01,
    }
    pred_w = pool.pred_words(base_cell['Xtr']); ytr = base_cell['ytr']
    cache = {}
    def evaluate(eps):
        key = round(float(eps), 10)
        if key in cache:
            return cache[key]
        qidx = pool.seq_order[score[pool.seq_order] <= score[leader] + eps]
        comp = CT8.ra_components(pred_w[qidx], ytr, pool.size[qidx],
                                 float(pool.size.min()), float(pool.size.max()))
        seq_q = pool.seq[qidx]
        veto = comp['VConPsi'] < CT8.VETO_MIN
        base = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
                + 0.30 * comp['VConPsi'])
        p = CT8.pick_argmax(base + 0.15 * comp['Vups'] - comp['penalty'],
                            seq_q, veto)
        jj = leader if p is None else int(qidx[p])
        out = {'eps': float(eps), 'Q': int(len(qidx)),
               'equiv_in': bool(pool.equiv[qidx].max() > 0.5),
               'equiv': float(pool.equiv[jj]), 'cf': float(cf[jj]),
               'acc_after': float(aa[jj]), 'size': float(pool.size[jj]),
               'uses_spur': float(pool.uses_spur[jj])}
        cache[key] = out
        return out
    if len(equiv_idx):
        eq_size_min = float(pool.size[equiv_idx].min())
        eq_rank = float(np.mean(pool.size < eq_size_min))
        gap_equiv = float(gaps[equiv_idx].min())
    else:
        eq_size_min = None; eq_rank = None; gap_equiv = None
    inj_gaps = []
    if injected:
        inj_idx = list(range(len(cand) - len(injected), len(cand)))
        inj_gaps = [float(gaps[i]) for i in inj_idx]
    diag = {'generated': bool(base_cell['generated']),
            'pool_equiv': bool(len(equiv_idx) > 0),
            'pool_size': int(len(cand)),
            'pool_min': float(pool.size.min()),
            'pool_min_before_trap': float(pool_min_before),
            'equiv_size_min': eq_size_min,
            'equiv_size_diff': (eq_size_min - float(pool.size.min()))
                               if eq_size_min is not None else None,
            'equiv_size_rank': eq_rank,
            'gap_equiv_min': gap_equiv,
            'leader_size': float(pool.size[leader]),
            'decoy_label_corr': float(base_cell['decoy_corr']),
            'n_injected': len(injected),
            'inj_gap_median': float(np.median(inj_gaps)) if inj_gaps else None,
            'size_eps_at_cap': bool(eps_map['SIZE'] >= 0.06 - 1e-12),
            'size_eps_at_floor': bool(eps_map['SIZE'] <= 0.01 + 1e-12)}
    return {'diag': diag, 'gates': {g: evaluate(eps_map[g]) for g in GATES}}


def run_rep(args):
    k, rep, base_seed = args
    draws = {nc: base_draws(k, rep, nc, base_seed) for nc in (2, 3, 4)}
    base_cells = {}
    for (truth, ops) in SEARCHES:
        nc = TRUTHS[truth][0]
        for env in ENVS:
            base_cells[(truth, ops, env)] = cell_compute(
                k, rep, truth, ops, env, draws[nc], base_seed)
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for name, (truth, ops, trap, sub) in CONSTRUCTIONS.items():
        rec['cells'][name] = {}
        for env in ENVS:
            rec['cells'][name][env] = evaluate_construction(
                k, rep, name, base_cells[(truth, ops, env)], base_seed)
    return rec


def arr(cells, gate, field):
    return np.array([c['gates'][gate][field] for c in cells], dtype=float)


def analyze(k, reps, rng):
    out = {}
    for name in CONSTRUCTIONS:
        out[name] = {}
        for env in ENVS:
            cells = [r['cells'][name][env] for r in reps]
            diags = [c['diag'] for c in cells]
            def med(field):
                v = [d[field] for d in diags if d[field] is not None]
                return float(np.median(v)) if v else None
            co = {'pool_equiv_rate': float(np.mean([d['pool_equiv'] for d in diags])),
                  'generated_rate': float(np.mean([d['generated'] for d in diags])),
                  'pool_size_median': med('pool_size'),
                  'pool_min_median': med('pool_min'),
                  'equiv_size_min_median': med('equiv_size_min'),
                  'equiv_size_diff_median': med('equiv_size_diff'),
                  'equiv_size_rank_median': med('equiv_size_rank'),
                  'gap_equiv_median': med('gap_equiv_min'),
                  'n_injected_median': med('n_injected'),
                  'inj_gap_median': med('inj_gap_median'),
                  'size_cap_rate': float(np.mean([d['size_eps_at_cap'] for d in diags])),
                  'size_floor_rate': float(np.mean([d['size_eps_at_floor'] for d in diags])),
                  'gates': {}, 'diffs': {}}
            for g in GATES:
                eps = arr(cells, g, 'eps'); eq = arr(cells, g, 'equiv')
                co['gates'][g] = {
                    'eps_median': float(np.median(eps)),
                    'Q_median': float(np.median(arr(cells, g, 'Q'))),
                    'equiv_in_rate': float(arr(cells, g, 'equiv_in').mean()),
                    'equiv': float(eq.mean()), 'equiv_n': int(eq.sum()),
                    'uses_spur': float(arr(cells, g, 'uses_spur').mean()),
                    'cf': float(np.nanmean(arr(cells, g, 'cf'))),
                    'acc_after': float(arr(cells, g, 'acc_after').mean()),
                    'size': float(arr(cells, g, 'size').mean())}
            for g in GATES:
                if g == 'F002':
                    continue
                for field in ('equiv', 'uses_spur'):
                    co['diffs'][f'{g}-F002_{field}'] = CT8.boot_diff(
                        arr(cells, g, field), arr(cells, 'F002', field), rng)
            co['diffs']['SIZE-SHUF-SIZE_equiv'] = CT8.boot_diff(
                arr(cells, 'SIZE', 'equiv'), arr(cells, 'SHUF-SIZE', 'equiv'), rng)
            # EQ uvjetno na pool_equiv
            pe = np.array([d['pool_equiv'] for d in diags], dtype=bool)
            co['eq_given_pool_equiv'] = {
                g: (float(arr(cells, g, 'equiv')[pe].mean()) if pe.any() else None)
                for g in ('SIZE', 'F002', 'F005')}
            out[name][env] = co
    leak = {}
    for name in CONSTRUCTIONS:
        eps_new = arr([r['cells'][name]['NEW'] for r in reps], 'SIZE', 'eps')
        eps_old = arr([r['cells'][name]['OLD'] for r in reps], 'SIZE', 'eps')
        y = np.r_[np.ones(len(eps_new)), np.zeros(len(eps_old))]
        leak[name] = float(CT8.auc_score(y, np.r_[eps_new, eps_old]))
    out['_leakage_auc_size_eps_to_NEW'] = leak
    return out


def cell_verdict(co, env, sub):
    """Vrati (status, detalji): PASS/FAIL/UNDECIDED po kriterijima."""
    g = co['gates']
    if co['pool_equiv_rate'] < 0.90:
        return 'UNDECIDED', {'reason': 'pool_equiv<0.90 generacijski zid',
                             'pool_equiv_rate': co['pool_equiv_rate']}
    best_fixed = max(g[f]['equiv'] for f in ('F001', 'F002', 'F005', 'F010'))
    det = {'size_eq': g['SIZE']['equiv'], 'best_fixed_eq': best_fixed,
           'f002_eq': g['F002']['equiv'],
           'size_spur': g['SIZE']['uses_spur'],
           'f002_spur': g['F002']['uses_spur']}
    if sub == 'C':
        ok = (g['SIZE']['equiv'] >= g['F002']['equiv'] - 0.05
              and g['SIZE']['uses_spur'] <= g['F002']['uses_spur'] + 0.10)
        det['c_trap'] = bool(ok)
        return ('PASS' if ok else 'FAIL'), det
    c_eq = g['SIZE']['equiv'] >= best_fixed - 0.05 and g['SIZE']['equiv'] >= 0.90
    det['c_eq'] = bool(c_eq)
    ok = c_eq
    if env == 'OLD':
        c_spur = g['SIZE']['uses_spur'] <= g['F002']['uses_spur'] + 0.10
        det['c_spur'] = bool(c_spur); ok = ok and c_spur
    if env == 'NEW':
        d = co['diffs']['SIZE-SHUF-SIZE_equiv']
        c_shuf = d['d'] >= 0.20 and d['ci'][0] > 0
        det['c_shuf'] = bool(c_shuf); det['shuf_diff'] = d
        ok = ok and c_shuf
    return ('PASS' if ok else 'FAIL'), det


def verdicts(results):
    out = {'subtests': {}, 'cells': {}}
    for sub in ('A', 'B', 'C'):
        names = [n for n, v in CONSTRUCTIONS.items() if v[3] == sub]
        statuses = []
        for k in (8, 16):
            for name in names:
                for env in ENVS:
                    st, det = cell_verdict(results[k][name][env], env, sub)
                    out['cells'][f'k{k}_{name}_{env}'] = {'status': st, **det}
                    statuses.append(st)
        # A valjanost non-minimalnosti
        valid = True
        if sub == 'A':
            # valjanost po konstrukciji, poolano preko k/env celija:
            # medijan diff>=4 ili medijan rank>=0.10 (pool_min je
            # beam-artefakt i ovisi o okolini, pa se ne trazi po celiji)
            for name in names:
                diffs = [results[k][name][env]['equiv_size_diff_median']
                         for k in (8, 16) for env in ENVS]
                ranks = [results[k][name][env]['equiv_size_rank_median']
                         for k in (8, 16) for env in ENVS]
                diffs = [d for d in diffs if d is not None]
                ranks = [r for r in ranks if r is not None]
                med_diff = float(np.median(diffs)) if diffs else None
                med_rank = float(np.median(ranks)) if ranks else None
                out['subtests'][f'A_valid_{name}'] = {
                    'median_diff': med_diff, 'median_rank': med_rank}
                if not ((med_diff is not None and med_diff >= 4)
                        or (med_rank is not None and med_rank >= 0.10)):
                    valid = False
            out['subtests']['A_nonminimal_valid'] = bool(valid)
        if sub == 'A' and not valid:
            out['subtests'][sub] = 'UNDECIDED'
        elif all(s == 'PASS' for s in statuses):
            out['subtests'][sub] = 'PASS'
        elif any(s == 'FAIL' for s in statuses):
            out['subtests'][sub] = 'FAIL'
        else:
            out['subtests'][sub] = 'UNDECIDED'
    out['package_pass'] = bool(all(out['subtests'][s] == 'PASS'
                                   for s in ('A', 'B', 'C')))
    return out


def holm_family(results):
    labels, ps = [], []
    for sub in ('A', 'B', 'C'):
        names = [n for n, v in CONSTRUCTIONS.items() if v[3] == sub]
        for k in (8, 16):
            for name in names:
                for env in ENVS:
                    for key in ('SIZE-F002_equiv', 'SIZE-F002_uses_spur'):
                        labels.append(f'k{k}_{name}_{env}_{key}')
                        ps.append(results[k][name][env]['diffs'][key]['p'])
                    if env == 'NEW':
                        labels.append(f'k{k}_{name}_{env}_SIZE-SHUF-SIZE_equiv')
                        ps.append(results[k][name][env]['diffs']
                                  ['SIZE-SHUF-SIZE_equiv']['p'])
    return dict(zip(labels, CT8.holm(ps)))


def main():
    pilot = '--pilot' in sys.argv
    quick = '--quick' in sys.argv
    base = PILOT_BASE if pilot else BASE_SEED
    reps_n = 2 if quick else (24 if pilot else REPS)
    print('CT-10 SIZE paket, stvarno, prijedlog nije kanon'
          + (' [PILOT]' if pilot else '') + (' [QUICK]' if quick else ''),
          flush=True)
    results = {}
    for k in (8, 16):
        tag = 'pilot_' if pilot else ''
        cache = f'{HERE}/cache_{tag}k{k}.json'
        reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache))
            print(f'k={k} cache {len(reps)}', flush=True)
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 4 if pilot or quick else 10
                for start in range(0, len(todo), step):
                    chunk = p.map(run_rep, [(k, r, base)
                                            for r in todo[start:start + step]])
                    reps.extend(chunk)
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        rng = np.random.default_rng(base + 700000 + k)
        results[k] = analyze(k, reps, rng)
        for name in CONSTRUCTIONS:
            for env in ENVS:
                co = results[k][name][env]
                print(k, name, env,
                      'pool_eq', round(co['pool_equiv_rate'], 3),
                      'eqsz', co['equiv_size_min_median'],
                      'diff', co['equiv_size_diff_median'],
                      'rank', None if co['equiv_size_rank_median'] is None
                      else round(co['equiv_size_rank_median'], 3),
                      'gap_eq', None if co['gap_equiv_median'] is None
                      else round(co['gap_equiv_median'], 3),
                      {g: (round(co['gates'][g]['eps_median'], 3),
                           round(co['gates'][g]['equiv'], 3),
                           round(co['gates'][g]['uses_spur'], 3))
                       for g in ('F001', 'F002', 'F005', 'SIZE', 'VALLEY',
                                 'SHUF-SIZE', 'ORACLE-ENV')},
                      flush=True)
    verd = verdicts(results)
    print('=== CT-10 PRESUDA ===')
    print(json.dumps(CT8.sanitize(verd), indent=1))
    if not pilot and not quick:
        json.dump(CT8.sanitize(
            {'results': {str(k): v for k, v in results.items()},
             'verdict': verd, 'holm_primary': holm_family(results)}),
            open(f'{HERE}/rezultati_ct10.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
