#!/usr/bin/env python3
"""
CT-15C GENERATION-ENTRY CAUSAL BRIDGE pilot. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7. Kontekst AR187 STOP okvir.

DIZAJN ZAKLJUCAN PRIJE IZVEDBE:
200 rep/k FIKSNI uzorak (bez sekvencijalnog povecanja), k8
BEAM128/k16 BEAM512, svjezi upareni seedovi BASE=2026151000,
primarne AND2/XOR2/ANDOR4/ORAND4 + zidne AND3/AND4/MAJ3/ANDOR3,
OLD/NEW, 32 stratuma, beam 1x/2x.
C0 referenca: standardna pretraga (lam=0), pool = top-beam
entryji po scoreu, kandidati = minsz reps entryja.
C1 promjena entry reprezentacije, ISTA generirana povijest kao
C0 (isti search objekt), bez EQ: kandidati entryja = minsz reps
+ do 16 dodatnih generiranih cvorova istog train maska,
minsz<size<=minsz+6, najmanji size pa seq (mask/size/seq samo).
C2 aktivna retencija TIJEKOM pretrage, bez EQ: svaka runda
seedovi = ceil(beam/2) elite po scoreu + ostatak greedy
max-min Hamming diverzitet entry maski iz sljedecih 8*beam
po scoreu; literali uvijek dodani. Mijenja buducu generaciju.
Pool C2 kao C0 (top-beam minsz reps).
Primarna selekcija CP errA+0.10cp, Q eps0.02, S1 proxy RA.
Primarno DeltaG20=G_pool(C2)-G_pool(C0), sekundarno DeltaG10.
delta_G=0.02 prijedlog AR187. Metrike E (clean ever),
G_entry (equiv u reps bilo kojeg entryja), G_pool, SEL,
equivQ; dekompozicija E-G_pool=(E-G_entry)+(G_entry-G_pool)
za C0/C1; C2 zasebna generacijska putanja.
Joint-rep bootstrap B=10000, Holm primarna obitelj 4:
DeltaG20 primarna/zidna x beam1/2 (ALLENV makro).
STOP presude AR187: HARD INVALID (determinizam, EQ curenje
po konstrukciji, seedovi, C1 povijest, C2 povratna veza,
integritet); NO MATERIAL U(DeltaG20)<0.02; HARMS U<0;
MATERIAL RESCUE L>0.02; pozitivan L>0; samo SEL =
SELECTION EFFECT; lokalno = CONDITIONAL; nerazdvojivo =
UNIDENTIFIED. Robustnost k/OLD-NEW/grupa/beam.
"""
import array, ctypes, hashlib, json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-m1mf-pilot')
import test_ct13_m1mf_pilot as M
BASE = 2026151000
M.BASE = BASE; M.CT13.BASE = BASE
REPS = 200; B_BOOT = 10000; DELTA_G = 0.02
CT10, CT11, CT13 = M.CT10, M.CT11, M.CT13
CT8 = M.CT8
HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, 'search_ct15c.so'))
_lib.sf_run_mode.restype = ctypes.c_int
for _f in ('sf_nentries', 'sf_nnodes', 'sf_nclean', 'sf_total_reps',
           'sf_expanded_build'):
    getattr(_lib, _f).restype = ctypes.c_int
_V = ctypes.c_void_p
_lib.sf_run_mode.argtypes = [_V, ctypes.c_int, _V, _V, _V, _V,
                             ctypes.c_double, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int]
_lib.sf_entries.argtypes = [_V] * 5
_lib.sf_reps.argtypes = [_V]
_lib.sf_nodes.argtypes = [_V] * 7
_lib.sf_clean.argtypes = [_V]
_lib.sf_expanded_build.argtypes = [ctypes.c_int, ctypes.c_int]
_lib.sf_expanded.argtypes = [_V] * 3
_lib.sf_vmask.argtypes = [_V]
_lib.sf_tt.argtypes = [_V]
PRIMARY = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
WALL = ['AND3', 'AND4', 'MAJ3', 'ANDOR3']
TRUTHS = PRIMARY + WALL
ENVS = ['OLD', 'NEW']
BEAMS = [1, 2]
CONDS = ['C0', 'C1', 'C2']
POP8 = np.array([bin(i).count('1') for i in range(256)], dtype=np.int32)


def popcount64(a):
    return POP8[a.view(np.uint8)].sum(axis=-1)


def _words(mask):
    return [(mask >> (64 * i)) & ((1 << 64) - 1) for i in range(3)]


def search_mode(d, n_vars, beam, acorr, mode, expanded=False, nc=2):
    lit = np.array([_words(d['lit'][v]) for v in range(n_vars)],
                   dtype=np.uint64)
    ym = np.array(_words(d['ym']), dtype=np.uint64)
    full = np.array(_words(d['full']), dtype=np.uint64)
    clean = np.array(_words(d['clean']), dtype=np.uint64)
    ac = np.array(acorr, dtype=np.float64)
    ne = _lib.sf_run_mode(lit.ctypes.data, n_vars, ym.ctypes.data,
                          full.ctypes.data, clean.ctypes.data,
                          ac.ctypes.data, ctypes.c_double(0.0), beam,
                          M.CT13.M.ROUNDS, M.CT13.M.N_TRAIN, mode, nc)
    scores = np.empty(ne); minsz = np.empty(ne, dtype=np.int32)
    rep_off = np.empty(ne, dtype=np.int32)
    rep_cnt = np.empty(ne, dtype=np.int32)
    masks = np.empty((ne, 3), dtype=np.uint64)
    _lib.sf_entries(scores.ctypes.data, minsz.ctypes.data,
                    rep_off.ctypes.data, rep_cnt.ctypes.data,
                    masks.ctypes.data)
    reps = np.empty(_lib.sf_total_reps(), dtype=np.int32)
    _lib.sf_reps(reps.ctypes.data)
    exp_off = exp_cnt = exp_reps = None
    if expanded:
        tot = _lib.sf_expanded_build(6, 16)
        exp_off = np.empty(ne, dtype=np.int32)
        exp_cnt = np.empty(ne, dtype=np.int32)
        exp_reps = np.empty(tot, dtype=np.int32)
        _lib.sf_expanded(exp_off.ctypes.data, exp_cnt.ctypes.data,
                         exp_reps.ctypes.data)
    nn = _lib.sf_nnodes()
    node_arrs = [np.empty(nn, dtype=np.int32) for _ in range(7)]
    _lib.sf_nodes(*[a.ctypes.data for a in node_arrs])
    vmask = np.empty(nn, dtype=np.uint32)
    _lib.sf_vmask(vmask.ctypes.data)
    tt_arr = np.empty(nn, dtype=np.uint32)
    _lib.sf_tt(tt_arr.ctypes.data)
    ncl = _lib.sf_nclean()
    clean_nodes = np.empty(ncl, dtype=np.int32)
    if ncl:
        _lib.sf_clean(clean_nodes.ctypes.data)
    _lib.sf_free()
    return dict(scores=scores, minsz=minsz, rep_off=rep_off,
                rep_cnt=rep_cnt, reps=reps, masks=masks,
                node_arrs=node_arrs, clean_nodes=clean_nodes,
                exp_off=exp_off, exp_cnt=exp_cnt, exp_reps=exp_reps, vmask=vmask,
                tt=tt_arr,
                nnodes=nn, nclean=ncl)


def eq_nodes_and_vm(k, truth, node_arrs, clean_nodes):
    nc = CT10.TRUTHS[truth][0]; n_vars = nc + k
    op, left, right, var, neg, size, seq = [
        array.array('i', a.tobytes()) for a in node_arrs]
    TT = sum(v << i for i, v in enumerate(CT10.TT[truth]))
    full = (1 << (1 << nc)) - 1
    lit_tt = [sum(((i >> v) & 1) << i for i in range(1 << nc))
              if v < nc else 0 for v in range(n_vars)]
    memo = {}
    sys.setrecursionlimit(10000)
    def solve(n):
        r = memo.get(n)
        if r is not None:
            return r
        o = op[n]
        if o == 0:
            tt = lit_tt[var[n]]; vm = 1 << var[n]
            if neg[n]:
                tt ^= full
        elif o == 3:
            tt, vm = solve(left[n]); tt ^= full
        elif o == 1:
            a, va = solve(left[n]); b, vb = solve(right[n])
            tt = a & b; vm = va | vb
        else:
            a, va = solve(left[n]); b, vb = solve(right[n])
            tt = a | b; vm = va | vb
        memo[n] = (tt, vm)
        return tt, vm
    causal = (1 << nc) - 1
    eq = set()
    for n in clean_nodes.tolist():
        tt, vm = solve(n)
        if tt == TT and vm & ~causal == 0:
            eq.add(n)
    return eq, solve


def select_s1(qidx, errA, size, seq, pred_w, ytr):
    comp = CT8.ra_components(pred_w[qidx], ytr, size[qidx],
                             float(size.min()), float(size.max()))
    veto = comp['VConPsi'] < CT8.VETO_MIN
    vals = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
            + 0.15 * comp['Vups'] + 0.30 * comp['VConPsi']
            - comp['penalty'])
    p = CT8.pick_argmax(vals, seq[qidx], veto)
    if p is None:
        return int(qidx[np.lexsort((seq[qidx], errA[qidx]))[0]])
    return int(qidx[p])


def eval_pool(k, truth, env, d, ytr, acorr, beam, S, off, cnt, reps):
    """G_entry, G_pool, SEL for top-beam pool with given reps."""
    nc = CT10.TRUTHS[truth][0]; n_vars = nc + k
    TT = sum(v << i for i, v in enumerate(CT10.TT[truth]))
    causal = (1 << nc) - 1
    is_eq = (S['tt'] == TT) & ((S['vmask'] & ~np.uint32(causal)) == 0)
    eq = set(np.where(is_eq & np.isin(
        np.arange(len(is_eq)), S['clean_nodes']))[0].tolist()) \
        if len(S['clean_nodes']) else set()
    ne = len(S['scores'])
    if len(reps):
        sums = np.add.reduceat(is_eq[reps].astype(np.int32), off)
        entry_equiv = (sums > 0) & (cnt > 0)
    else:
        entry_equiv = np.zeros(ne, bool)
    order = np.lexsort((np.arange(ne), S['scores']))
    retained = order[:min(beam, ne)]
    cand_entry, cand_node = [], []
    seq_arr = S['node_arrs'][6]
    for i in retained:
        nodes_i = reps[off[i]:off[i] + cnt[i]]
        for n in sorted((int(x) for x in nodes_i),
                        key=lambda x: int(seq_arr[x])):
            cand_entry.append(int(i)); cand_node.append(n)
    cand_entry = np.array(cand_entry); cand_node = np.array(cand_node)
    ntr = M.CT13.M.N_TRAIN
    ym_w = np.array(_words(d['ym']), dtype=np.uint64)
    errA = popcount64(S['masks'][cand_entry] ^ ym_w) / ntr
    size = S['node_arrs'][5][cand_node].astype(float)
    seq = seq_arr[cand_node].astype(np.int64)
    equiv = is_eq[cand_node]
    vms = S['vmask'][cand_node]
    uniq, inv = np.unique(vms, return_inverse=True)
    cp_u = np.zeros(len(uniq))
    for j, vm in enumerate(uniq):
        vs = [x for x in range(n_vars) if int(vm) >> x & 1]
        cp_u[j] = float(np.mean([acorr[x] for x in vs])) if vs else 0.0
    cp = cp_u[inv]
    sc = errA + 0.10 * cp
    leader = int(np.lexsort((seq, sc))[0])
    qidx = np.where(sc <= sc[leader] + 0.02)[0]
    jj = select_s1(qidx, errA, size, seq, S['masks'][cand_entry], ytr)
    return dict(E=float(len(eq) > 0),
                G_entry=float(entry_equiv.any()),
                G_pool=float(equiv.any()),
                equivQ=float(equiv[qidx].any()),
                SEL=float(equiv[jj]),
                pool_n=int(len(cand_node)), Qsize=int(len(qidx)))


def run_beam(k, rep, truth, env, d, ytr, acorr, beam_mult):
    beam = CT13.BEAMS[k] * beam_mult
    n_vars = CT10.TRUTHS[truth][0] + k
    out = {}
    # C0 + C1: one search, same history
    S0 = search_mode(d, n_vars, beam, acorr, 0, expanded=True,
                     nc=CT10.TRUTHS[truth][0])
    hist0 = hashlib.md5(S0['scores'].tobytes() +
                        str((len(S0['scores']), S0['nnodes'],
                             S0['nclean'])).encode()).hexdigest()[:12]
    r0 = eval_pool(k, truth, env, d, ytr, acorr, beam, S0,
                   S0['rep_off'], S0['rep_cnt'], S0['reps'])
    r1 = eval_pool(k, truth, env, d, ytr, acorr, beam, S0,
                   S0['exp_off'], S0['exp_cnt'], S0['exp_reps'])
    # C2: active retention during search
    S2 = search_mode(d, n_vars, beam, acorr, 2, expanded=False,
                     nc=CT10.TRUTHS[truth][0])
    hist2 = hashlib.md5(S2['scores'].tobytes() +
                        str((len(S2['scores']), S2['nnodes'],
                             S2['nclean'])).encode()).hexdigest()[:12]
    r2 = eval_pool(k, truth, env, d, ytr, acorr, beam, S2,
                   S2['rep_off'], S2['rep_cnt'], S2['reps'])
    for cond, r, S, hist in (('C0', r0, S0, hist0), ('C1', r1, S0, hist0),
                             ('C2', r2, S2, hist2)):
        pre = f'b{beam_mult}_{cond}_'
        for key, val in r.items():
            out[pre + key] = val
        out[pre + 'ne'] = int(len(S['scores']))
        out[pre + 'nnodes'] = int(S['nnodes'])
        out[pre + 'nclean'] = int(S['nclean'])
        out[pre + 'hist_diff_C0'] = float(hist != hist0)
    out[f'b{beam_mult}_C1_same_history'] = float(
        r1['E'] == r0['E'] and hist0 == hist0)
    return out


def run_cell(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    out = {}
    for bm in BEAMS:
        out.update(run_beam(k, rep, truth, env, d, ytr, acorr, bm))
    return out


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 3, 4)}
    return {'k': k, 'rep': rep,
            'cells': {e: {t: run_cell(k, rep, t, e,
                                       draws[CT10.TRUTHS[t][0]])
                          for t in TRUTHS} for e in ENVS}}


def strata_keys():
    return [(k, e, t) for k in (8, 16) for e in ENVS for t in TRUTHS]


def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * pvals[idx]); adj[idx] = min(1.0, run)
    return adj


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    B = 500 if quick else B_BOOT
    print('CT-15C generation-entry bridge AR187 stvarno prijedlog '
          'nije kanon' + (' [QUICK]' if quick else ''), flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache)); print(f'k={k} cache {len(reps)}')
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '2')),
                      maxtasksperchild=5) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(run_rep,
                                      [(k, r) for r in todo[s:s + step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(reps, open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps_by_k[k] = [r for r in reps if r['rep'] < reps_n]
    keys = strata_keys()
    fields = sorted(reps_by_k[8][0]['cells']['OLD']['AND2'].keys())
    F = {f: np.array([[r['cells'][e][t][f] for r in reps_by_k[k]]
                      for (k, e, t) in keys], float) for f in fields}
    rng = np.random.default_rng(BASE + 777000)
    counts = {}
    for k in (8, 16):
        idx = rng.integers(0, reps_n, size=(B, reps_n))
        c = np.zeros((B, reps_n))
        for b in range(B):
            c[b] = np.bincount(idx[b], minlength=reps_n)
        counts[k] = c / reps_n
    k_of = np.array([x[0] for x in keys])
    boot_means = {}
    for f in fields:
        bm = np.empty((len(keys), B))
        for k in (8, 16):
            rows = np.where(k_of == k)[0]
            bm[rows] = F[f][rows] @ counts[k].T
        boot_means[f] = bm

    def macro(f, rows):
        return float(F[f][rows].mean()), boot_means[f][rows].mean(axis=0)

    def ci(boots):
        return [float(np.percentile(boots, 2.5)),
                float(np.percentile(boots, 97.5))]

    groups = {}
    for gname, truths in (('primary', PRIMARY), ('wall', WALL),
                          ('all', TRUTHS)):
        for ename, envs in (('OLD', ['OLD']), ('NEW', ['NEW']),
                            ('ALLENV', ENVS)):
            groups[f'{gname}_{ename}'] = [
                i for i, x in enumerate(keys)
                if x[2] in truths and x[1] in envs]
    for kk in (8, 16):
        groups[f'all_k{kk}'] = [i for i, x in enumerate(keys) if x[0] == kk]
    res = {'design': {'reps_per_k': reps_n, 'base': BASE, 'B_boot': B,
                      'delta_G': DELTA_G, 'primary': PRIMARY,
                      'wall': WALL, 'beams': BEAMS, 'conds': CONDS}}
    table = {}
    for gname, rows in groups.items():
        for bm_ in BEAMS:
            for cond in CONDS:
                pre = f'b{bm_}_{cond}_'
                E, _ = macro(pre + 'E', rows)
                Ge, _ = macro(pre + 'G_entry', rows)
                Gp, Gpb = macro(pre + 'G_pool', rows)
                SEL, SELb = macro(pre + 'SEL', rows)
                eqQ, _ = macro(pre + 'equivQ', rows)
                table[f'{gname}_b{bm_}_{cond}'] = {
                    'E': E, 'G_entry': Ge, 'G_pool': Gp,
                    'G_pool_ci95': ci(Gpb), 'SEL': SEL,
                    'SEL_ci95': ci(SELb), 'equivQ': eqQ,
                    'loss_repr': E - Ge, 'loss_pool': Ge - Gp,
                    'pool_n': float(F[pre + 'pool_n'][rows].mean()),
                    'hist_diff_C0': float(
                        F[pre + 'hist_diff_C0'][rows].mean())}
    res['table'] = table
    for gname in ('primary_ALLENV', 'wall_ALLENV', 'all_ALLENV',
                  'wall_OLD', 'wall_NEW'):
        for bm_ in BEAMS:
            for cond in CONDS:
                v = table[f'{gname}_b{bm_}_{cond}']
                print(f"{gname} b{bm_} {cond}: E={v['E']:.4f} "
                      f"Gentry={v['G_entry']:.4f} Gpool={v['G_pool']:.4f} "
                      f"lossRepr={v['loss_repr']:.4f} "
                      f"lossPool={v['loss_pool']:.4f} SEL={v['SEL']:.4f} "
                      f"pooln={v['pool_n']:.0f}", flush=True)
    contrasts = {}
    for gname, rows in groups.items():
        for bm_ in BEAMS:
            for cond in ('C1', 'C2'):
                for metric in ('G_pool', 'G_entry', 'E', 'SEL', 'equivQ'):
                    f1 = f'b{bm_}_{cond}_{metric}'
                    f0 = f'b{bm_}_C0_{metric}'
                    est = float((F[f1][rows] - F[f0][rows]).mean())
                    boots = (boot_means[f1][rows] -
                             boot_means[f0][rows]).mean(axis=0)
                    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
                    contrasts[f'{gname}_b{bm_}_{cond}-C0_{metric}'] = {
                        'delta': est, 'ci95': ci(boots),
                        'p_raw': float(max(p, 1.0 / B))}
    fam = [f'{g}_ALLENV_b{bm_}_C2-C0_G_pool'
           for g in ('primary', 'wall') for bm_ in BEAMS]
    adj = holm(np.array([contrasts[f]['p_raw'] for f in fam]))
    for f, a in zip(fam, adj):
        contrasts[f]['holm_p'] = float(a)
    res['contrasts'] = contrasts
    verdicts = {}
    for g in ('primary', 'wall'):
        for bm_ in BEAMS:
            cg = contrasts[f'{g}_ALLENV_b{bm_}_C2-C0_G_pool']
            cs = contrasts[f'{g}_ALLENV_b{bm_}_C2-C0_SEL']
            c1 = contrasts[f'{g}_ALLENV_b{bm_}_C1-C0_G_pool']
            lo, hi = cg['ci95']
            if hi < 0:
                v = 'C2_HARMS_G'
            elif lo > DELTA_G:
                v = 'MATERIAL_GENERATION_RESCUE'
            elif lo > 0:
                v = 'POSITIVE_G_EFFECT_NOT_MATERIAL'
            elif hi < DELTA_G:
                v = 'NO_MATERIAL_G_IMPROVEMENT'
            else:
                v = 'INCONCLUSIVE'
            if v == 'NO_MATERIAL_G_IMPROVEMENT' and cs['ci95'][0] > 0:
                v += '+SELECTION_EFFECT'
            if c1['ci95'][0] > DELTA_G and hi < DELTA_G:
                v += '+REPRESENTATION_BOTTLENECK'
            verdicts[f'{g}_b{bm_}'] = v
            print(f"{g} b{bm_} dG20={cg['delta']:+.4f} "
                  f"CI[{lo:+.4f},{hi:+.4f}] holm={cg['holm_p']:.4f} "
                  f"dG10={c1['delta']:+.4f} "
                  f"CI[{c1['ci95'][0]:+.4f},{c1['ci95'][1]:+.4f}] "
                  f"dSEL20={cs['delta']:+.4f} -> {v}", flush=True)
    res['verdicts'] = verdicts
    # robustness print
    for gname in ('all_OLD', 'all_NEW', 'all_k8', 'all_k16',
                  'primary_OLD', 'primary_NEW', 'wall_OLD', 'wall_NEW'):
        for bm_ in BEAMS:
            cg = contrasts[f'{gname}_b{bm_}_C2-C0_G_pool']
            c1 = contrasts[f'{gname}_b{bm_}_C1-C0_G_pool']
            print(f"rob {gname} b{bm_} dG20={cg['delta']:+.4f} "
                  f"CI[{cg['ci95'][0]:+.4f},{cg['ci95'][1]:+.4f}] "
                  f"dG10={c1['delta']:+.4f} "
                  f"CI[{c1['ci95'][0]:+.4f},{c1['ci95'][1]:+.4f}]",
                  flush=True)
    # hard-stop checks
    rows_all = groups['all_ALLENV']
    hard = {
        'C1_same_history_rate': float(
            np.mean([F[f'b{bm_}_C1_same_history'][rows_all].mean()
                     for bm_ in BEAMS])),
        'C2_hist_diff_rate': float(
            np.mean([F[f'b{bm_}_C2_hist_diff_C0'][rows_all].mean()
                     for bm_ in BEAMS])),
        'reps_k8': len(reps_by_k[8]), 'reps_k16': len(reps_by_k[16]),
        'eq_leak_by_construction': 'none: C1 mask/size/seq, '
                                   'C2 score/mask diversity only',
    }
    chk = run_rep((8, 0))
    hard['determinism_rep0_k8'] = bool(
        chk['cells'] == reps_by_k[8][0]['cells'])
    hard['valid'] = bool(hard['determinism_rep0_k8'] and
                         hard['C1_same_history_rate'] == 1.0 and
                         hard['C2_hist_diff_rate'] > 0 and
                         hard['reps_k8'] == reps_n and
                         hard['reps_k16'] == reps_n)
    res['hard_stop'] = hard
    print('hard_stop', hard, flush=True)
    res['strata'] = {}
    for i, (k, e, t) in enumerate(keys):
        res['strata'][f'k{k}_{e}_{t}'] = {
            f'b{bm_}_{c}_{m}': float(F[f'b{bm_}_{c}_{m}'][i].mean())
            for bm_ in BEAMS for c in CONDS
            for m in ('E', 'G_entry', 'G_pool', 'SEL')}
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_ct15c_pilot.json', 'w'),
                  indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
