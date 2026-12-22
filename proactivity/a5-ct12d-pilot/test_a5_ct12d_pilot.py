#!/usr/bin/env python3
"""
CT-12D pilot matched-marginal decoys. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. Kriteriji zakljucani PRIJE izvedbe.
Kontekst AR160: CT-12C zatvoren negativan pilot; CT-12D novi
aparat/konstrukcija, ne automatski P0, bez slabljenja K1/K2/K3,
bez podesavanja CT-12C B konstrukcija, bez biranja po EQ.
Pilot NE donosi EQ presudu; DeltaEQ se ne mjeri.

CILJ: mamci s jednakom marginalnom tocnoscu prema oznaci
(P(decoy=label)=0.90 u ocekivanju, kao A=OLD agree=0.90), ali
razlicitom uvjetnom korelacijskom strukturom, uz ocuvanje joint
errA x size i preklapanje potpore neekvivalenata.

DIZAJN: 100 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026131000, AND2/XOR2/ANDOR4/ORAND4, zamrznuti poolovi
(generacija errA+0.008*size, CT-11 G1 aparat). A=OLD.
B konstrukcije (sve marginalna tocnost mamca 0.90 u ocekivanju;
kalibracija samo iz strukturnih vjerojatnosti istine, ne EQ):
 B_COND_X0: agree 0.98 ako x0=1, 0.82 ako x0=0.
 B_ERR_X0_ONLY: agree 0.80 ako x0=1, 1.00 ako x0=0.
 B_ASYM_FN: flip samo kad label=1, P(flip|label=1)=0.10/py.
 B_ASYM_FP: flip samo kad label=0, P(flip|label=0)=0.10/(1-py).
 B_MIX_ASYM: pola mamaca ASYM_FN, pola ASYM_FP.
 B_COND_PARITY: agree 0.98/0.82 po paritetu x0^x1 (nc=2) ili
   x0^x2 (nc=4), balansirani stratumi.
 B_SHARED_ERR: zajednicka flip maska svih mamaca, P(flip)=0.10
   (UKLONJENA prije pune izvedbe: quick provjera pokazala je da su
   svi mamci identicni, pool unosa < beam, degenerirana
   konstrukcija, ne k-mamac okolina; kriteriji nepromijenjeni).
 B_PAIR_ANTICORR_ERR: parovi dijele ud; paran flip ud<0.10,
   neparan flip 0.10<=ud<0.20.
 B_ERR_CAUSAL_AGREE: flip samo kad x_{j mod nc}=label,
   P(flip|agree)=0.10/P(x_j=label) (enumeracija istine).
 B_ERR_CAUSAL_DISAGREE: flip samo kad x_{j mod nc}!=label,
   P(flip|disagree)=0.10/P(x_j!=label).
Mjeri se: marginalna tocnost mamca vs cista oznaka, prevalencija,
predznacena korelacija s oznakom, tocnost po x0/label stratumima,
srednja korelacija pogresaka medu mamcima, acorr uzrocni/mamci,
support overlap histograma (sum min(pA,pB), nepokrivena A masa).

KRITERIJI K1/K2/K3 NEPROMIJENJENI iz CT-12C (PO ISTINI):
K1: |pool_equiv_B-A|<=0.05; rel. pool size<=0.10;
  SMD errA<=0.10; SMD size<=0.10. Prolaz k = sve 4 istine.
K2: TV joint hist equiv<=0.15 i non-equiv<=0.15; razlika
  percentila ranga najboljeg ekvivalenta<=0.10;
  |log(Q_OFF_B/Q_OFF_A)| eps=0.02 <=0.35; |equiv_frac razlika|
  <=0.02. Prolaz k = sve 4 istine.
K3: makro D_A*D_B<0, |D_B|>=0.10, inverzija >=3/4 istine;
  D_quorum eps=0.01 makro D_Q^A<0<D_Q^B, |D_Q^B|>=0.05,
  lokalna inverzija >=3/4 istine, p_def>=0.25 sve 4 istine.
Ostvarivost: K1+K2+K3 na oba k. Ako nijedna: neidentificirano
u aparatu, ne poraz CorrPena. Marginalno podudaranje
prijavljuje se deskriptivno, ne mijenja limite.
Quick provjera 2 rep otkrila je da degenerirana konstrukcija
(zajednicka flip maska, svi mamci identicni) daje manje pool
unosa od beam sirine; tada se koristi tocna Python pretraga
search_gen_corr umjesto C replike, kriteriji nepromijenjeni.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct11-corrpen-isolation')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct10-size-package')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct11_corrpen_isolation as CT11
CT10 = CT11.CT10; CT8 = CT11.CT8; CT4 = CT11.CT4; M = CT11.M

BASE = 2026131000
REPS = int(os.environ.get('REPS', '100'))
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_B = ['B_COND_X0', 'B_ERR_X0_ONLY', 'B_ASYM_FN', 'B_ASYM_FP',
          'B_MIX_ASYM', 'B_COND_PARITY', 'B_PAIR_ANTICORR_ERR', 'B_ERR_CAUSAL_AGREE',
          'B_ERR_CAUSAL_DISAGREE']
MATCH_B = []


def make_dataset(Xtr, ytr, lab, nc, k, envB):
    lit, ym, full = CT4.masks_of(Xtr.tolist(), ytr.tolist(), nc + k)
    clean = 0
    for i, v in enumerate(lab):
        if v: clean |= 1 << i
    return {'lit': lit, 'ym': ym, 'full': full, 'clean': clean}, envB


def spur_copy(target_cols, ud, agree):
    return np.where(ud < agree, target_cols, 1 - target_cols)



def causal_acc(truth, nc):
    """P(x_j = label) tocno enumeracijom, po uzrocnoj varijabli."""
    _nc, f, _py = CT10.TRUTHS[truth]
    grid = np.array([[(i >> j) & 1 for j in range(nc)]
                     for i in range(2 ** nc)])
    lab = f(grid)
    return [float(np.mean(grid[:, j] == lab)) for j in range(nc)]


def build_X(name, k, truth, dr, rep):
    nc, f, py = CT10.TRUTHS[truth]
    xc = dr['xc_tr']; lab = f(xc)
    ud = dr['ud_tr']
    lab_c = np.repeat(lab[:, None], k, 1)
    if name == 'A_OLD':
        spur = spur_copy(lab_c, ud, 0.90)
    elif name == 'B_COND_X0':
        agree = np.where(xc[:, [0]] == 1, 0.98, 0.82)
        spur = np.where(ud < agree, lab_c, 1 - lab_c)
    elif name == 'B_ERR_X0_ONLY':
        agree = np.where(xc[:, [0]] == 1, 0.80, 1.00)
        spur = np.where(ud < agree, lab_c, 1 - lab_c)
    elif name == 'B_ASYM_FN':
        flip = (lab_c == 1) & (ud < 0.10 / py)
        spur = np.where(flip, 1 - lab_c, lab_c)
    elif name == 'B_ASYM_FP':
        flip = (lab_c == 0) & (ud < 0.10 / (1 - py))
        spur = np.where(flip, 1 - lab_c, lab_c)
    elif name == 'B_MIX_ASYM':
        spur = lab_c.copy()
        half = k // 2
        flip_fn = (lab_c[:, :half] == 1) & (ud[:, :half] < 0.10 / py)
        spur[:, :half] = np.where(flip_fn, 1 - lab_c[:, :half],
                                  lab_c[:, :half])
        flip_fp = (lab_c[:, half:] == 0) & (ud[:, half:] < 0.10 / (1 - py))
        spur[:, half:] = np.where(flip_fp, 1 - lab_c[:, half:],
                                  lab_c[:, half:])
    elif name == 'B_COND_PARITY':
        par = xc[:, 0] ^ xc[:, 1 if nc == 2 else 2]
        agree = np.where(par[:, None] == 1, 0.98, 0.82)
        spur = np.where(ud < agree, lab_c, 1 - lab_c)
    elif name == 'B_SHARED_ERR':
        flip = ud[:, [0]] < 0.10
        spur = np.where(flip, 1 - lab_c, lab_c)
    elif name == 'B_PAIR_ANTICORR_ERR':
        spur = lab_c.copy()
        for j in range(k):
            u = ud[:, j - (j % 2)]
            flip = (u < 0.10) if j % 2 == 0 else ((u >= 0.10) & (u < 0.20))
            spur[:, j] = np.where(flip, 1 - lab, lab)
    elif name in ('B_ERR_CAUSAL_AGREE', 'B_ERR_CAUSAL_DISAGREE'):
        accs = causal_acc(truth, nc)
        spur = lab_c.copy()
        for j in range(k):
            acc_j = accs[j % nc]
            same = xc[:, j % nc] == lab
            if name == 'B_ERR_CAUSAL_AGREE':
                cond, fp = same, min(1.0, 0.10 / acc_j)
            else:
                cond, fp = ~same, min(1.0, 0.10 / (1 - acc_j))
            flip = cond & (ud[:, j] < fp)
            spur[:, j] = np.where(flip, 1 - lab, lab)
    else:
        raise ValueError(name)
    X = np.hstack([xc, spur]).astype(int)
    y = np.where(dr['un_tr'] < M.LABEL_NOISE, 1 - lab, lab)
    return X, y, lab


def decoy_stats(X, lab, nc):
    spur = X[:, nc:]
    err = (spur != lab[:, None]).astype(float)
    acc = 1.0 - err.mean()
    prev = float(spur.mean())
    # predznacena korelacija mamca s cistom oznakom, sredina po mamcima
    corrs = []
    for j in range(spur.shape[1]):
        if spur[:, j].std() > 0 and lab.std() > 0:
            corrs.append(np.corrcoef(spur[:, j], lab)[0, 1])
    x0 = X[:, 0]
    def acc_mask(m):
        return float(1.0 - err[m].mean()) if m.any() else None
    # srednja korelacija pogresaka medu mamcima
    if spur.shape[1] > 1 and err.std(axis=0).min() > 0:
        cm = np.corrcoef(err.T)
        iu = np.triu_indices(spur.shape[1], 1)
        err_corr = float(np.nanmean(cm[iu]))
    else:
        err_corr = None
    return {'decoy_acc': float(acc), 'decoy_prev': prev,
            'decoy_corr_lab': float(np.mean(corrs)) if corrs else None,
            'decoy_acc_x0_1': acc_mask(x0 == 1),
            'decoy_acc_x0_0': acc_mask(x0 == 0),
            'decoy_acc_lab1': acc_mask(lab == 1),
            'decoy_acc_lab0': acc_mask(lab == 0),
            'decoy_err_corr': err_corr}


def cand_arrays(cand):
    return {'errA': np.array([c['errA'] for c in cand]),
            'size': np.array([c['size'] for c in cand], float),
            'equiv': np.array([c['equiv'] for c in cand], float),
            'cp': np.array([c['corrpen'] for c in cand])}


def hist2d(errA, size, w):
    h, _, _ = np.histogram2d(errA, size, weights=w,
                             bins=[[0, .05, .1, .2, .35, 1.01],
                                   [0, 3, 5, 7, 10, 1e9]])
    p = h / h.sum() if h.sum() else h
    return [float(x) for x in p.ravel()]


def summarize(arr, w=None):
    errA, size, equiv, cp = arr['errA'], arr['size'], arr['equiv'], arr['cp']
    if w is None: w = np.ones(len(errA))
    eq = equiv > 0.5
    order = np.argsort(errA, kind='mergesort')
    leader = order[0]
    def wmean(x, m):
        return float(np.sum(w[m] * x[m]) / np.sum(w[m])) if m.any() and np.sum(w[m]) > 0 else None
    def wsd(x, m):
        mu = wmean(x, m)
        return float(np.sqrt(np.sum(w[m] * (x[m] - mu) ** 2) / np.sum(w[m]))) if mu is not None else None
    allm = np.ones(len(errA), bool)
    q_off = float(np.sum(w[errA <= errA[leader] + 0.02]))
    if eq.any():
        ranks = np.empty(len(errA)); ranks[order] = np.arange(len(errA))
        rankpct = float(ranks[eq].min() / max(len(errA) - 1, 1))
        _a, _b = wmean(cp, eq), wmean(cp, ~eq)
        d_cp = _a - _b if _a is not None and _b is not None else None
    else:
        rankpct = None; d_cp = None
    quorum = errA <= errA[leader] + 0.01
    defined = bool(np.sum(w[quorum & eq]) > 0 and np.sum(w[quorum & ~eq]) > 0)
    d_q = (wmean(cp, quorum & eq) - wmean(cp, quorum & ~eq)) if defined else None
    return {'pool_equiv': bool(eq.any()), 'pool_size': int(len(errA)),
            'equiv_frac': float(np.sum(w[eq]) / np.sum(w)),
            'errA_mean': wmean(errA, allm), 'errA_sd': wsd(errA, allm),
            'size_mean': wmean(size, allm), 'size_sd': wsd(size, allm),
            'd_cp': d_cp, 'd_q': d_q, 'defined': defined,
            'q01': float(np.sum(w[quorum])), 'q_off': q_off,
            'best_eq_rank_pct': rankpct,
            'hist_equiv': hist2d(errA[eq], size[eq], w[eq]) if eq.any() else None,
            'hist_nonequiv': hist2d(errA[~eq], size[~eq], w[~eq])}




def build_candidates_fallback(k, d, truth, acorr):
    """Tocna Python pretraga kad pool ima manje unosa od beama."""
    nc = CT10.TRUTHS[truth][0]
    beam = 128 if k == 8 else 512
    pool, state, generated = CT11.search_gen_corr(
        d, nc + k, beam, truth, acorr, 0.0)
    items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
    cand = []
    for mask, (score, e, sz, vmask) in items:
        reps = state[mask][1] if mask in state else {e: 0}
        for expr, seq in sorted(reps.items(), key=lambda kv: kv[1]):
            vs = sorted(CT11.CT3._vars_of(expr, set()))
            cand.append({
                'e': expr, 'seq': int(seq), 'vars': vs,
                'size': CT11.CT3.expr_size(expr),
                'errA': (mask ^ d['ym']).bit_count() / M.N_TRAIN,
                'corrpen': float(np.mean([acorr[v] for v in vs]))
                           if vs else 0.0,
                'equiv': CT10.equiv_truth(expr, truth)})
    return cand, generated


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for truth in TRUTHS:
        nc = CT10.TRUTHS[truth][0]
        dr = draws[nc]
        _, envB, *_ = CT10.dataset(k, truth, 'OLD', dr)
        cell = {}; arrays = {}
        for name in ['A_OLD'] + DATA_B:
            X, y, lab = build_X(name, k, truth, dr, rep)
            d, _ = make_dataset(X, y, lab, nc, k, envB)
            acorr = CT11.acorr_of(d, nc + k)
            try:
                cand, _ = CT11.build_candidates(k, d, envB, truth, acorr, 0.0)
            except ValueError:
                cand, _ = build_candidates_fallback(k, d, truth, acorr)
            arr = cand_arrays(cand); arrays[name] = arr
            s = summarize(arr)
            s['acorr_causal'] = float(np.mean(acorr[:nc]))
            s['acorr_spur'] = float(np.mean(acorr[nc:]))
            s['unmatched'] = 0.0
            s.update(decoy_stats(X, lab, nc))
            cell[name] = s
        rec['cells'][truth] = cell
    return rec


def agg(recs, k, truth, name):
    cells = [r['cells'][truth][name] for r in recs if r['k'] == k]
    def mean(key):
        vals = [c[key] for c in cells if c[key] is not None]
        return float(np.mean(vals)) if vals else None
    hist_eq = np.mean([c['hist_equiv'] for c in cells if c['hist_equiv']], axis=0) \
        if any(c['hist_equiv'] for c in cells) else None
    hist_ne = np.mean([c['hist_nonequiv'] for c in cells], axis=0)
    return {key: mean(key) for key in
            ['pool_equiv', 'pool_size', 'equiv_frac', 'errA_mean', 'errA_sd',
             'size_mean', 'size_sd', 'd_cp', 'd_q', 'defined', 'q01', 'q_off',
             'best_eq_rank_pct', 'acorr_causal', 'acorr_spur', 'unmatched',
             'decoy_acc', 'decoy_prev', 'decoy_corr_lab', 'decoy_acc_x0_1',
             'decoy_acc_x0_0', 'decoy_acc_lab1', 'decoy_acc_lab0',
             'decoy_err_corr']} | \
           {'hist_equiv': hist_eq.tolist() if hist_eq is not None else None,
            'hist_nonequiv': hist_ne.tolist()}


def tv(p, q):
    if p is None or q is None: return None
    return float(0.5 * np.sum(np.abs(np.array(p) - np.array(q))))


def fmt(x):
    return 'None' if x is None else f'{x:+.3f}'


def main():
    cache = os.path.join(HERE, f'cache_reps{REPS}.json')
    if os.path.exists(cache):
        recs = json.load(open(cache))
    else:
        tasks = [(k, rep) for k in (8, 16) for rep in range(REPS)]
        with Pool(4) as pool:
            recs = pool.map(run_rep, tasks)
        json.dump(recs, open(cache, 'w'))
    names = DATA_B + MATCH_B
    out = {'reps': REPS, 'base': BASE, 'cells': {}, 'verdicts': {}}
    lines = []
    for k in (8, 16):
        for truth in TRUTHS:
            a = agg(recs, k, truth, 'A_OLD')
            out['cells'][f'k{k}_{truth}_A_OLD'] = a
            lines.append(f"k{k} {truth} A_OLD pool_eq={a['pool_equiv']:.3f} "
                         f"D_CP={fmt(a['d_cp'])} D_Q={fmt(a['d_q'])} "
                         f"p_def={a['defined']:.2f} acorr_c={a['acorr_causal']:.3f} "
                         f"acorr_s={a['acorr_spur']:.3f} Qoff={a['q_off']:.1f} "
                         f"decoy_acc={a['decoy_acc']:.3f} "
                         f"decoy_corr={a['decoy_corr_lab']:+.3f} "
                         f"errcorr={a['decoy_err_corr']:+.3f}")
            for name in names:
                b = agg(recs, k, truth, name)
                out['cells'][f'k{k}_{truth}_{name}'] = b
                lines.append(f"  {name} pool_eq={b['pool_equiv']:.3f} "
                             f"D_CP={fmt(b['d_cp'])} D_Q={fmt(b['d_q'])} "
                             f"p_def={b['defined']:.2f} acorr_c={b['acorr_causal']:.3f} "
                             f"acorr_s={b['acorr_spur']:.3f} Qoff={b['q_off']:.1f} "
                             f"decoy_acc={b['decoy_acc']:.3f} "
                             f"decoy_corr={b['decoy_corr_lab']:+.3f} "
                             f"errcorr={b['decoy_err_corr']:+.3f}")
    for name in names:
        for k in (8, 16):
            rows = []
            for truth in TRUTHS:
                a = out['cells'][f'k{k}_{truth}_A_OLD']
                b = out['cells'][f'k{k}_{truth}_{name}']
                row = {'truth': truth,
                       'd_pool_equiv': abs(b['pool_equiv'] - a['pool_equiv']),
                       'rel_pool_size': abs(b['pool_size'] - a['pool_size']) / a['pool_size'],
                       'smd_errA': abs(b['errA_mean'] - a['errA_mean']) / max(a['errA_sd'], 1e-9),
                       'smd_size': abs(b['size_mean'] - a['size_mean']) / max(a['size_sd'], 1e-9),
                       'tv_equiv': tv(a['hist_equiv'], b['hist_equiv']),
                       'tv_nonequiv': tv(a['hist_nonequiv'], b['hist_nonequiv']),
                       'd_rankpct': abs(b['best_eq_rank_pct'] - a['best_eq_rank_pct'])
                       if b['best_eq_rank_pct'] is not None
                       and a['best_eq_rank_pct'] is not None else 9.0,
                       'log_q_ratio': abs(np.log(max(b['q_off'], .5) / max(a['q_off'], .5))),
                       'd_equiv_frac': abs(b['equiv_frac'] - a['equiv_frac']),
                       'd_cp_a': a['d_cp'], 'd_cp_b': b['d_cp'],
                       'd_q_a': a['d_q'], 'd_q_b': b['d_q'],
                       'p_def_b': b['defined'], 'unmatched': b['unmatched'],
                       'support_overlap_nonequiv': float(np.sum(np.minimum(
                           a['hist_nonequiv'], b['hist_nonequiv']))),
                       'support_overlap_equiv': float(np.sum(np.minimum(
                           a['hist_equiv'], b['hist_equiv'])))
                           if a['hist_equiv'] and b['hist_equiv'] else None,
                       'uncovered_a_nonequiv': float(np.sum(
                           np.array(a['hist_nonequiv'])[
                               np.array(b['hist_nonequiv']) == 0])),
                       'd_decoy_acc': abs(b['decoy_acc'] - a['decoy_acc']),
                       'decoy_acc_b': b['decoy_acc'],
                       'decoy_corr_b': b['decoy_corr_lab'],
                       'decoy_err_corr_b': b['decoy_err_corr'],
                       'acorr_spur_b': b['acorr_spur'],
                       'acorr_causal_b': b['acorr_causal']}
                row['K1_truth'] = bool(row['d_pool_equiv'] <= 0.05 and
                                       row['rel_pool_size'] <= 0.10 and
                                       row['smd_errA'] <= 0.10 and row['smd_size'] <= 0.10)
                row['K2_truth'] = bool((row['tv_equiv'] or 9) <= 0.15 and
                                       row['tv_nonequiv'] <= 0.15 and
                                       row['d_rankpct'] <= 0.10 and
                                       row['log_q_ratio'] <= 0.35 and
                                       row['d_equiv_frac'] <= 0.02)
                rows.append(row)
            def macro(key):
                vals = [r[key] for r in rows if r[key] is not None]
                return float(np.mean(vals)) if vals else None
            m = {key: macro(key) for key in rows[0]
                 if key not in ('truth', 'K1_truth', 'K2_truth')}
            n_inv = sum(1 for r in rows if r['d_cp_b'] is not None and r['d_cp_a'] * r['d_cp_b'] < 0)
            n_inv_q = sum(1 for r in rows if r['d_q_a'] is not None
                          and r['d_q_b'] is not None and r['d_q_a'] < 0 < r['d_q_b'])
            K1 = all(r['K1_truth'] for r in rows)
            K2 = all(r['K2_truth'] for r in rows)
            K3 = bool(m['d_cp_b'] is not None and m['d_q_b'] is not None and m['d_cp_a'] * m['d_cp_b'] < 0 and abs(m['d_cp_b']) >= 0.10
                      and n_inv >= 3 and m['d_q_a'] < 0 < m['d_q_b']
                      and abs(m['d_q_b']) >= 0.05 and n_inv_q >= 3
                      and all(r['p_def_b'] >= 0.25 for r in rows))
            out['verdicts'][f'{name}_k{k}'] = {
                'macro': m, 'n_inv': n_inv, 'n_inv_q': n_inv_q,
                'K1': K1, 'K2': K2, 'K3': K3, 'rows': rows,
                'class': 'match' if name in MATCH_B else 'data'}
            lines.append(f"{name} k{k}: K1={K1} K2={K2} K3={K3} "
                         f"D_A={fmt(m['d_cp_a'])} D_B={fmt(m['d_cp_b'])} "
                         f"DQ_A={fmt(m['d_q_a'])} DQ_B={fmt(m['d_q_b'])} "
                         f"inv={n_inv}/4 invQ={n_inv_q}/4 "
                         f"maxSMDerr={max(r['smd_errA'] for r in rows):.2f} "
                         f"maxSMDsize={max(r['smd_size'] for r in rows):.2f} "
                         f"maxTVne={max(r['tv_nonequiv'] for r in rows):.3f} "
                         f"maxlogQ={max(r['log_q_ratio'] for r in rows):.2f} "
                         f"minpdef={min(r['p_def_b'] for r in rows):.2f} "
                         f"maxDacc={max(r['d_decoy_acc'] for r in rows):.3f} "
                         f"minSupNE={min(r['support_overlap_nonequiv'] for r in rows):.3f} "
                         f"acorrS={m['acorr_spur_b']:.3f} "
                         f"acorrC={m['acorr_causal_b']:.3f}")
    feasible = [n for n in DATA_B if all(
        out['verdicts'][f'{n}_k{k}']['K1'] and out['verdicts'][f'{n}_k{k}']['K2']
        and out['verdicts'][f'{n}_k{k}']['K3'] for k in (8, 16))]
    out['feasible_data'] = feasible
    lines.append(f"FEASIBLE_DATA={feasible}")
    json.dump(out, open(os.path.join(HERE, 'rezultati_ct12d_pilot.json'), 'w'), indent=1)
    txt = '\n'.join(lines)
    open(os.path.join(HERE, 'rezultati_ct12d_pilot.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
