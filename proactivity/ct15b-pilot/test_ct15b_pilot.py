#!/usr/bin/env python3
"""
CT-15B RETENTION pilot. STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON.
Kanon REF v0.9.7. Kontekst AR186: CT-15B prije CT-15C.
Hipoteza za falsifikaciju: retencijski gubitak nije zaseban
funkcionalni problem nego posljedica promijenjene distribucije
kandidata pri povecanju beama.

DIZAJN ZAKLJUCAN PRIJE IZVEDBE:
200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026150000, primarne AND2/XOR2/ANDOR4/ORAND4 + zidne
AND3/AND4/MAJ3/ANDOR3, OLD/NEW, 32 stratuma, makro jednake
tezine primarna/zidna/sve i OLD/NEW odvojeno.
Beam {1x,2x}: search jednom po beamu; SVE retencijske
intervencije biraju isti broj entryja (beam) iz ISTOG skupa
generiranih entryja tog searcha. Bez EQ u R0/R1/placebo.
R0 standardna: top-beam po (score, entry).
R1 kontrolirana alternativna (bez EQ/evaluacijskih oznaka):
ceil(beam/2) elite top-score + ostatak greedy max-min
Hamming udaljenost train maske prema vec zadrzanima,
iz sljedecih 8*beam entryja po scoreu (diverzitetni
univerzum), tie nizi score pa entry. Definirana prije
pune izvedbe; quick provjera otkrila fancy-indexing bug (R1=R0) i
ctypes temporary lifetime bug u C greedy pozivu (maske
oslobodjene prije poziva), oba popravljena; k16 cache iz
korumpiranog C poziva obrisan i ponovno izveden.
R2 ORACLE dijagnosticka gornja granica, NEOSTVARIVA:
najbolji equiv entry (ako postoji u reps entryja) + top
beam-1 ostalih; inace R0. Ne predstavlja mehanizam.
RP placebo: slucajnih beam entryja, seeded.
Primarna selekcija CP score errA+0.10cp, Q eps0.02, S1 proxy
RA; sekundarno OFF eps0.02 S1, S0, ONE tau0.01 (bez tuninga).
Metrike po R/beam: E=P(equiv ever clean), G=P(equiv retained),
L_R=E-G, P(G|E), equivQ, SEL svugdje ukljucujuci 2x,
A=P(equivQ|G), S=P(SEL|equivQ) makro stratumski omjeri,
koherentni gubitci lossG=1-G, lossA=G-equivQ,
lossS=equivQ-SEL. Joint-rep bootstrap B=10000.
Primarna obitelj Holm 8: R1-R0 DeltaG i DeltaSEL za
primarna/zidna x beam1/2 (env makro). Kriterij po celiji:
funkcionalno usko grlo ako DeltaG>0 i DeltaSEL>0, oba CI
iskljucuju 0; samo G = retencijski rescue bez funkcionalnog;
bez G = odbacuje se ova intervencija, ne klasa retencije.
Kontrole: RP placebo retencija, placebo Q, score-blind S,
permutacija equiv oznaka (sinteticki oznaceno).
"""
import array, ctypes, json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-m1mf-pilot')
import test_ct13_m1mf_pilot as M
M.BASE = 2026150000
M.CT13.BASE = M.BASE
BASE = M.BASE; REPS = 200; B_BOOT = 10000
CT10, CT11, CT13, PILOT = M.CT10, M.CT11, M.CT13, M.PILOT
CT8 = M.CT8; SF = CT13.SF
HERE = os.path.dirname(os.path.abspath(__file__))
_GREEDY = ctypes.CDLL(os.path.join(HERE, 'greedy_diverse.so'))
_GREEDY.greedy_diverse.restype = ctypes.c_int
_GREEDY.greedy_diverse.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_void_p]
PRIMARY = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
WALL = ['AND3', 'AND4', 'MAJ3', 'ANDOR3']
TRUTHS = PRIMARY + WALL
ENVS = ['OLD', 'NEW']
BEAMS = [1, 2]
RETS = ['R0', 'R1', 'R2', 'RP']
POP8 = np.array([bin(i).count('1') for i in range(256)], dtype=np.int32)


def popcount64(a):
    return POP8[a.view(np.uint8)].sum(axis=-1)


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


def retention_sets(scores, masks, entry_equiv, beam, rng):
    ne = len(scores)
    # exact top-(elite+8beam) by (score, entry), tie-safe partition
    elite_n0 = (beam + 1) // 2
    U = min(ne, elite_n0 + 8 * beam)
    if U < ne:
        thr = np.partition(scores, U - 1)[U - 1]
        below = np.where(scores < thr)[0]
        equal = np.where(scores == thr)[0]  # ascending entry
        cand_u = np.concatenate([below, equal[:U - len(below)]])
    else:
        cand_u = np.arange(ne)
    order = cand_u[np.lexsort((cand_u, scores[cand_u]))]
    r0 = order[:beam]
    elite_n = (beam + 1) // 2
    universe = order[:min(ne, elite_n + 8 * beam)]
    sel_pos = np.empty(beam, dtype=np.int32)
    mu = np.ascontiguousarray(masks[universe])
    su = np.ascontiguousarray(scores[universe])
    rc = _GREEDY.greedy_diverse(
        mu.ctypes.data, su.ctypes.data,
        len(universe), elite_n, beam, sel_pos.ctypes.data)
    assert rc == 0
    selected = universe[sel_pos].tolist()
    r1 = np.array(selected)
    eq_entries = np.where(entry_equiv)[0]
    if len(eq_entries):
        best_eq = int(eq_entries[np.lexsort(
            (eq_entries, scores[eq_entries]))[0]])
        # top beam-1 excluding best_eq, exact tie-safe
        U2 = min(ne, beam)
        if U2 < ne:
            thr2 = np.partition(scores, U2 - 1)[U2 - 1]
            below2 = np.where(scores < thr2)[0]
            equal2 = np.where(scores == thr2)[0]
            cand2 = np.concatenate([below2, equal2[:U2 - len(below2)]])
        else:
            cand2 = np.arange(ne)
        order2 = cand2[np.lexsort((cand2, scores[cand2]))]
        rest = [int(x) for x in order2 if x != best_eq]
        if len(rest) < beam - 1:
            # best_eq was in top-beam; need next entry by (score,entry)
            rest_set = set(rest) | {best_eq}
            cand3 = np.where(~np.isin(np.arange(ne),
                                      list(rest_set)))[0]
            nxt = cand3[np.lexsort((cand3, scores[cand3]))[0]]
            rest.append(int(nxt))
        rest = rest[:beam - 1]
        r2 = np.array([best_eq] + rest)
    else:
        r2 = r0.copy()
    rp = rng.choice(ne, size=beam, replace=False)
    return {'R0': r0, 'R1': r1, 'R2': r2, 'RP': rp}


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


def run_beam(k, rep, truth, env, d, Xtr, ytr, acorr, beam_mult, rng):
    nc = CT10.TRUTHS[truth][0]; n_vars = nc + k
    beam = CT13.BEAMS[k] * beam_mult
    scores, minsz, rep_off, rep_cnt, reps, node_arrs, clean_nodes, masks = \
        SF.search_fast(d, n_vars, beam, acorr, 0.0, M.CT13.M.ROUNDS,
                       M.CT13.M.N_TRAIN)
    eq, solve = eq_nodes_and_vm(k, truth, node_arrs, clean_nodes)
    ne = len(scores)
    is_eq_node = np.zeros(len(node_arrs[0]), bool)
    if eq:
        is_eq_node[np.array(sorted(eq))] = True
    if len(reps):
        sums = np.add.reduceat(is_eq_node[reps].astype(np.int32),
                                rep_off)
        entry_equiv = (sums > 0) & (rep_cnt > 0)
    else:
        entry_equiv = np.zeros(ne, bool)
    sets = retention_sets(scores, masks, entry_equiv, beam, rng)
    union_entries = sorted(set().union(*[set(s.tolist())
                                          for s in sets.values()]))
    # candidate universe over union entries
    cand_entry, cand_node = [], []
    seq_arr = node_arrs[6]; size_arr = node_arrs[5]
    for i in union_entries:
        nodes_i = reps[rep_off[i]:rep_off[i] + rep_cnt[i]]
        for n in sorted((int(x) for x in nodes_i),
                        key=lambda x: int(seq_arr[x])):
            cand_entry.append(i); cand_node.append(n)
    cand_entry = np.array(cand_entry); cand_node = np.array(cand_node)
    ntr = M.CT13.M.N_TRAIN
    ym_w = np.array([(d['ym'] >> (64 * i)) & ((1 << 64) - 1)
                     for i in range(3)], dtype=np.uint64)
    err_union = popcount64(masks[union_entries] ^ ym_w) / ntr
    err_map = dict(zip(union_entries, err_union))
    errA = np.array([err_map[int(i)] for i in cand_entry], float)
    size = size_arr[cand_node].astype(float)
    seq = seq_arr[cand_node].astype(np.int64)
    equiv = is_eq_node[cand_node]
    cp = np.empty(len(cand_node)); cp_cache = {}
    for j, n in enumerate(cand_node):
        vm = solve(int(n))[1]
        v = cp_cache.get(vm)
        if v is None:
            vs = [x for x in range(n_vars) if vm >> x & 1]
            v = float(np.mean([acorr[x] for x in vs])) if vs else 0.0
            cp_cache[vm] = v
        cp[j] = v
    pred_w = masks[cand_entry]
    # validate mask = prediction words (bit order) once per beam-cell
    yw = CT8.BitPool.pack_vec(ytr)
    err_check = popcount64(pred_w ^ yw) / ntr
    assert np.max(np.abs(err_check - errA)) < 1e-9, 'mask/pred mismatch'
    entry_to_cand = {}
    for j, i in enumerate(cand_entry):
        entry_to_cand.setdefault(int(i), []).append(j)
    out = {f'b{beam_mult}_E': float(len(eq) > 0),
           f'b{beam_mult}_ne': int(ne),
           f'b{beam_mult}_oracle_reachable': float(entry_equiv.any())}
    for R in RETS:
        idx = np.array([j for i in sets[R]
                        for j in entry_to_cand[int(i)]], dtype=int)
        pre = f'b{beam_mult}_{R}_'
        out[pre + 'G'] = float(equiv[idx].any())
        out[pre + 'pool_n'] = int(len(idx))
        out[pre + 'overlap_R0'] = float(
            len(set(sets[R].tolist()) & set(sets['R0'].tolist())) / beam)
        for P, sc_all in (('CP', errA + 0.10 * cp), ('OFF', errA)):
            if P == 'OFF' and R not in ('R0', 'R1'):
                continue
            sc = sc_all[idx]
            leader_local = int(np.lexsort((seq[idx], sc))[0])
            q_local = np.where(sc <= sc[leader_local] + 0.02)[0]
            qidx = idx[q_local]
            out[pre + f'{P}_equivQ'] = float(equiv[qidx].any())
            out[pre + f'{P}_Qsize'] = int(len(qidx))
            jj1 = select_s1(qidx, errA, size, seq, pred_w, ytr)
            out[pre + f'{P}_SEL'] = float(equiv[jj1])
            if P == 'CP':
                jj0 = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                           errA[qidx]))[0]])
                out[pre + 'S0_SEL'] = float(equiv[jj0])
                u = errA + 0.01 * size
                jjo = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                           u[qidx]))[0]])
                out[pre + 'ONE_SEL'] = float(equiv[jjo])
                if R == 'R0':
                    qpl = rng.choice(idx, size=len(qidx), replace=False)
                    out[pre + 'placeboQ_equivQ'] = float(equiv[qpl].any())
                    out[pre + 'blindS_SEL'] = float(
                        equiv[int(rng.choice(qidx))])
                    eqp = rng.permutation(equiv[idx])
                    out[pre + 'perm_equivQ'] = float(
                        eqp[q_local].any())
    return out


def run_cell(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    rng = np.random.default_rng(BASE + 910000 + 10000 * k + 100 * rep
                                + 10 * TRUTHS.index(truth)
                                + ENVS.index(env))
    out = {}
    for bm in BEAMS:
        out.update(run_beam(k, rep, truth, env, d, Xtr, ytr, acorr,
                            bm, rng))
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
    reps_n = 4 if quick else REPS
    B = 500 if quick else B_BOOT
    print('CT-15B retention pilot AR186 stvarno prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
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
    # field arrays [32, reps]
    fields = sorted(reps_by_k[8][0]['cells']['OLD']['AND2'].keys())
    F = {}
    for f in fields:
        F[f] = np.array([[r['cells'][e][t][f] for r in reps_by_k[k]]
                         for (k, e, t) in keys], float)
    # joint-rep bootstrap stratum means via count matrices
    rng = np.random.default_rng(BASE + 777000)
    boot_means = {}
    counts = {}
    for k in (8, 16):
        idx = rng.integers(0, reps_n, size=(B, reps_n))
        c = np.zeros((B, reps_n))
        for b in range(B):
            c[b] = np.bincount(idx[b], minlength=reps_n)
        counts[k] = c / reps_n
    k_of = np.array([x[0] for x in keys])
    for f in fields:
        bm = np.empty((len(keys), B))
        for k in (8, 16):
            rows = np.where(k_of == k)[0]
            bm[rows] = F[f][rows] @ counts[k].T
        boot_means[f] = bm

    def macro(f, rows):
        return float(F[f][rows].mean()), boot_means[f][rows].mean(axis=0)

    def ratio_macro(num_f, den_f, rows):
        # stratum ratio of sums, macro mean; boot from boot means
        ests, boots = [], []
        for r in rows:
            den = F[den_f][r].sum()
            ests.append(F[num_f][r].sum() / den if den > 0 else np.nan)
            bd = boot_means[den_f][r]
            boots.append(np.where(bd > 0, boot_means[num_f][r] /
                                  np.where(bd > 0, bd, 1), np.nan))
        return float(np.nanmean(ests)), np.nanmean(np.array(boots), axis=0)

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
    res = {'design': {'reps_per_k': reps_n, 'base': BASE, 'B_boot': B,
                      'primary': PRIMARY, 'wall': WALL, 'beams': BEAMS,
                      'rets': RETS}}
    table = {}
    for gname, rows in groups.items():
        for bm_ in BEAMS:
            for R in RETS:
                pre = f'b{bm_}_{R}_'
                G, Gb = macro(pre + 'G', rows)
                eqQ, _ = macro(pre + 'CP_equivQ', rows)
                SEL, SELb = macro(pre + 'CP_SEL', rows)
                pGE, pGEb = ratio_macro(pre + 'G', f'b{bm_}_E', rows)
                A, Ab = ratio_macro(pre + 'CP_equivQ', pre + 'G', rows)
                S, Sb = ratio_macro(pre + 'CP_SEL', pre + 'CP_equivQ', rows)
                Eest, Eboots = macro(f'b{bm_}_E', rows)
                table[f'{gname}_b{bm_}_{R}'] = {
                    'E': Eest, 'G': G, 'G_ci95': ci(Gb),
                    'L_R': Eest - G, 'P_G_given_E': pGE,
                    'equivQ': eqQ, 'A': A, 'S': S,
                    'SEL': SEL, 'SEL_ci95': ci(SELb),
                    'lossG': 1 - G, 'lossA': G - eqQ,
                    'lossS': eqQ - SEL,
                    'overlap_R0': float(F[pre + 'overlap_R0'][rows].mean()),
                    'pool_n': float(F[pre + 'pool_n'][rows].mean())}
    res['table'] = table
    for gname in ('primary_ALLENV', 'wall_ALLENV', 'all_ALLENV',
                  'primary_OLD', 'primary_NEW', 'wall_OLD', 'wall_NEW'):
        for bm_ in BEAMS:
            for R in RETS:
                v = table[f'{gname}_b{bm_}_{R}']
                print(f"{gname} b{bm_} {R}: E={v['E']:.4f} G={v['G']:.4f} "
                      f"LR={v['L_R']:.4f} P(G|E)={v['P_G_given_E']:.4f} "
                      f"A={v['A']:.4f} S={v['S']:.4f} SEL={v['SEL']:.4f} "
                      f"ov={v['overlap_R0']:.3f}", flush=True)
    # contrasts
    contrasts = {}
    for gname, rows in groups.items():
        for bm_ in BEAMS:
            for R in ('R1', 'R2', 'RP'):
                for metric, fld in (('G', 'G'), ('SEL', 'CP_SEL'),
                                    ('equivQ', 'CP_equivQ')):
                    f1, f0 = f'b{bm_}_{R}_{fld}', f'b{bm_}_R0_{fld}'
                    est = float((F[f1][rows] - F[f0][rows]).mean())
                    boots = (boot_means[f1][rows] -
                             boot_means[f0][rows]).mean(axis=0)
                    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
                    contrasts[f'{gname}_b{bm_}_{R}-R0_{metric}'] = {
                        'delta': est, 'ci95': ci(boots),
                        'p_raw': float(max(p, 1.0 / B))}
    # primary Holm family 8: R1-R0 G/SEL primary/wall x beam, ALLENV
    fam = [f'{g}_ALLENV_b{bm_}_R1-R0_{m}' for g in ('primary', 'wall')
           for bm_ in BEAMS for m in ('G', 'SEL')]
    adj = holm(np.array([contrasts[f]['p_raw'] for f in fam]))
    for f, a in zip(fam, adj):
        contrasts[f]['holm_p'] = float(a)
    res['contrasts'] = contrasts
    verdicts = {}
    for g in ('primary', 'wall'):
        for bm_ in BEAMS:
            cg = contrasts[f'{g}_ALLENV_b{bm_}_R1-R0_G']
            cs = contrasts[f'{g}_ALLENV_b{bm_}_R1-R0_SEL']
            if cg['ci95'][0] > 0 and cs['ci95'][0] > 0:
                v = 'FUNCTIONAL_BOTTLENECK'
            elif cg['ci95'][0] > 0:
                v = 'RETENTION_RESCUE_ONLY'
            elif cg['ci95'][1] < 0:
                v = 'R1_HARMS_G'
            else:
                v = 'NO_G_IMPROVEMENT'
            verdicts[f'{g}_b{bm_}'] = v
            print(f"{g} b{bm_} R1-R0 dG={cg['delta']:+.4f} "
                  f"CI[{cg['ci95'][0]:+.4f},{cg['ci95'][1]:+.4f}] "
                  f"holm={cg['holm_p']:.4f} dSEL={cs['delta']:+.4f} "
                  f"CI[{cs['ci95'][0]:+.4f},{cs['ci95'][1]:+.4f}] "
                  f"holm={cs['holm_p']:.4f} -> {v}", flush=True)
    res['verdicts'] = verdicts
    for gname in ('primary_ALLENV', 'wall_ALLENV'):
        for bm_ in BEAMS:
            for R in ('R2', 'RP'):
                cg = contrasts[f'{gname}_b{bm_}_{R}-R0_G']
                cs = contrasts[f'{gname}_b{bm_}_{R}-R0_SEL']
                print(f"{gname} b{bm_} {R}-R0 dG={cg['delta']:+.4f} "
                      f"CI[{cg['ci95'][0]:+.4f},{cg['ci95'][1]:+.4f}] "
                      f"dSEL={cs['delta']:+.4f} "
                      f"CI[{cs['ci95'][0]:+.4f},{cs['ci95'][1]:+.4f}]",
                      flush=True)
    # controls + secondary selectors makro all
    rows = groups['all_ALLENV']
    ctrl = {}
    for bm_ in BEAMS:
        for f in (f'b{bm_}_R0_placeboQ_equivQ', f'b{bm_}_R0_blindS_SEL',
                  f'b{bm_}_R0_perm_equivQ', f'b{bm_}_R0_CP_equivQ',
                  f'b{bm_}_R0_S0_SEL', f'b{bm_}_R0_ONE_SEL',
                  f'b{bm_}_R1_S0_SEL', f'b{bm_}_R1_ONE_SEL',
                  f'b{bm_}_R0_OFF_SEL', f'b{bm_}_R1_OFF_SEL',
                  f'b{bm_}_oracle_reachable'):
            if f in F:
                ctrl[f] = float(F[f][rows].mean())
    res['controls_makro'] = ctrl
    print('controls', {k: round(v, 4) for k, v in ctrl.items()},
          flush=True)
    # strata table primary cell b1 R0/R1
    res['strata'] = {}
    for i, (k, e, t) in enumerate(keys):
        res['strata'][f'k{k}_{e}_{t}'] = {
            **{f'b{bm_}_E': float(F[f'b{bm_}_E'][i].mean())
               for bm_ in BEAMS},
            **{f'b{bm_}_{R}_{m}': float(F[f'b{bm_}_{R}_{m}'][i].mean())
               for bm_ in BEAMS for R in RETS
               for m in ('G', 'CP_SEL')}}
    chk = run_rep((8, 0))
    res['determinism_rep0_k8'] = bool(
        chk['cells'] == reps_by_k[8][0]['cells'])
    print('determinism', res['determinism_rep0_k8'], flush=True)
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_ct15b_pilot.json', 'w'),
                  indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
