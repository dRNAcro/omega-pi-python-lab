#!/usr/bin/env python3
"""
CT-14A/CT-14B pilot po odobrenom protokolu AR184.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
AR182 operativno planiranje. Funkcionalna lokalizacija
neuspjeha, NE dokaz broja mehanizama.

DIZAJN ZAKLJUCAN PRIJE IZVEDBE:
200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026148000. Istine primarne AND2/XOR2/ANDOR4/ORAND4
i zidne (ranije neuspjesne/gramaticki zid CT-3/CT-10)
AND3/AND4/MAJ3/ANDOR3, OLD/NEW, 32 stratuma
k x okolina x istina, makro jednake tezine zasebno
primarna grupa (16), zidna grupa (16), sve (32) deskriptivno.
Bez EQ oznaka u konstrukciji; equiv samo evaluacija.

CT-14A GENERATION WALL: budzet sweep beam {0.5,1,2}x
osnovni. G_b=P(EQ u Pool|budzet b). Generacija vs
retencija: gen_ever = ekvivalent medju clean cvorovima
searcha (ikad generiran), G = ekvivalent zadrzan u beam
poolu; retencijski gubitak = gen_ever bez G. Prvo
pojavljivanje = min seq ekvivalentnog clean cvora,
zadrzani min seq ekvivalenta u poolu (deskriptivno).
KRITERIJI: zid istine DA ako G(1x)<0.50 makro preko
k/okolina; budzet rescue DA ako DeltaG(2x-1x)>=0.10 i
Holm CI iskljucuje 0 (obitelj 8 istina); zid opstaje
ako G(2x)<0.50.

CT-14B ACCESS WALL (budzet 1x, isti poolovi):
P OFF errA / CP errA+0.10cp; Q eps {0.01,0.02,0.05} po
P-scoreu + tie_frac0.05 errA prag; S0 argmin(errA,size,
seq), S1 proxy RA score-blind (CT-8). Primarna celija
P=CP,Q=eps0.02,S=S1; ostale sekundarno.
A=P(EQ u Q|EQ u Pool), S=P(Selected=EQ|EQ u Q),
P(sel)=G*A*S identitet provjeren. Gubitci:
lossG=1-G, lossA=G(1-A), lossS=GA(1-S), udjeli u
ukupnom gubitku. Dominantna faza ako udio>0.50.
Joint-rep cluster bootstrap B=10000 (isti rep unutar k
preko stratuma), omjeri ponovno racunani po uzorku.
Biljezenje: presjek Q_eps02/tie, equiv_in_Q, identitet
odabira (idx+seq) primarne celije.
KONTROLE: placebo Q slucajni iste velicine (seeded),
score-blind S slucajni u Q, ONE-SELECTOR tau=0.01,
permutacija equiv oznaka u poolu (sinteticki oznaceno:
A_placebo ocekivano ~ udio Q). Sinteticka kontrola
estimatora s poznatim G/A/S oznacena, nije empirijski
nalaz. Bez EQ tuninga, pragovi prije izvedbe.
"""
import array, json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct13-m1mf-pilot')
import test_ct13_m1mf_pilot as M
M.BASE = 2026148000
M.CT13.BASE = M.BASE
BASE = M.BASE; REPS = 200; B_BOOT = 10000
CT10, CT11, CT13, PILOT = M.CT10, M.CT11, M.CT13, M.PILOT
CT8 = M.CT8; SF = CT13.SF
HERE = os.path.dirname(os.path.abspath(__file__))
PRIMARY = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
WALL = ['AND3', 'AND4', 'MAJ3', 'ANDOR3']
TRUTHS = PRIMARY + WALL
ENVS = ['OLD', 'NEW']
BUDGETS = [0.5, 1.0, 2.0]
EPS = [0.01, 0.02, 0.05]


def light_gen(k, d, truth, acorr, beam):
    """gen_ever/G/prvi seq. Ekvivalentni cvor nuzno je clean
    (maska = cista oznaka na trainu), pa se equiv provjerava
    samo na clean cvorovima DP-om istinosne tablice."""
    nc = CT10.TRUTHS[truth][0]; n_vars = nc + k
    scores, minsz, rep_off, rep_cnt, reps, node_arrs, clean_nodes, masks = \
        SF.search_fast(d, n_vars, beam, acorr, 0.0, M.CT13.M.ROUNDS,
                       M.CT13.M.N_TRAIN)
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
    eq_nodes = set()
    for n in clean_nodes.tolist():
        tt, vm = solve(n)
        if tt == TT and vm & ~causal == 0:
            eq_nodes.add(n)
    gen_seq = min((seq[n] for n in eq_nodes), default=None)
    beam_idx = np.argpartition(scores, beam - 1)[:beam]
    ret_seq = None; pool_n = 0
    for i in beam_idx:
        nodes_i = reps[rep_off[i]:rep_off[i] + rep_cnt[i]]
        pool_n += len(nodes_i)
        for n in nodes_i.tolist():
            if n in eq_nodes:
                ret_seq = seq[n] if ret_seq is None else min(ret_seq,
                                                             seq[n])
    return {'_raw': (scores, minsz, rep_off, rep_cnt, reps,
                     node_arrs, clean_nodes, masks),
            'gen_ever': float(gen_seq is not None),
            'G': float(ret_seq is not None),
            'gen_seq': gen_seq, 'ret_seq': ret_seq,
            'pool_n': int(pool_n)}


def build_full_from_raw(k, d, envB, truth, acorr, raw):
    """Isto kao CT13.build_candidates_beam ali bez ponovnog searcha."""
    nc = CT10.TRUTHS[truth][0]
    scores, minsz, rep_off, rep_cnt, reps, node_arrs, clean_nodes, masks = raw
    beam = CT13.BEAMS[k]
    cache = {}
    beam_idx = np.argpartition(scores, beam - 1)[:beam]
    cand = []
    seq_arr = node_arrs[6]
    for i in sorted(int(x) for x in beam_idx):
        nodes_i = reps[rep_off[i]:rep_off[i] + rep_cnt[i]]
        for n in sorted((int(x) for x in nodes_i),
                        key=lambda x: int(seq_arr[x])):
            cand.append({'e': SF.expr_of(n, node_arrs, cache),
                         'seq': int(seq_arr[n]), '_entry': i})
    lit, ym, n = d['lit'], d['ym'], M.CT13.M.N_TRAIN
    ee = CT11.L7.EnvErr(envB)
    for c in cand:
        e = c['e']
        vs = sorted(CT11.CT3._vars_of(e, set()))
        c['vars'] = vs; c['nvar'] = len(vs)
        c['uses_spur'] = any(v >= nc for v in vs)
        c['size'] = CT11.CT3.expr_size(e)
        mw = masks[c.pop('_entry')]
        ym_w = [(ym >> (64 * i)) & ((1 << 64) - 1) for i in range(3)]
        pc = sum(bin(int(mw[i]) ^ ym_w[i]).count('1') for i in range(3))
        c['errA'] = float(pc / n)
        c['errB'] = ee.err(e)
        c['corrpen'] = float(np.mean([acorr[v] for v in vs])) if vs else 0.0
        c['equiv'] = CT10.equiv_truth(e, truth)
    return cand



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


def run_cell(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    beam0 = CT13.BEAMS[k]
    out = {}; raw1 = None
    for b in BUDGETS:
        lg = light_gen(k, d, truth, acorr, int(beam0 * b))
        if b == 1.0:
            raw1 = lg.pop('_raw')
        else:
            lg.pop('_raw')
        out[f'gen_ever_{b}'] = lg['gen_ever']
        out[f'G_{b}'] = lg['G']
        out[f'pool_n_{b}'] = lg['pool_n']
        if b == 1.0:
            out['gen_seq'] = lg['gen_seq']; out['ret_seq'] = lg['ret_seq']
    cand = build_full_from_raw(k, d, envB, truth, acorr, raw1)
    arr = PILOT.cand_arrays(cand)
    errA, cp, size = arr['errA'], arr['cp'], arr['size']
    equiv = arr['equiv'] > 0.5
    seq = np.array([c['seq'] for c in cand])
    pool = CT8.BitPool(cand, nc + k)
    pred_w = pool.pred_words(Xtr)
    n = len(cand)
    out['pool_equiv_full'] = float(equiv.any())
    order_off = np.lexsort((seq, errA))
    m0 = max(1, int(math.ceil(0.05 * n)))
    q_tie = np.where(errA <= errA[order_off[m0 - 1]])[0]
    rng = np.random.default_rng(BASE + 900000 + 10000 * k + 100 * rep
                                + 10 * TRUTHS.index(truth)
                                + ENVS.index(env))
    scores = {'OFF': errA.copy(), 'CP': errA + 0.10 * cp}
    for P in ('OFF', 'CP'):
        sc = scores[P]
        leader = int(np.lexsort((seq, sc))[0])
        qs = {f'eps{e}': np.where(sc <= sc[leader] + e)[0] for e in EPS}
        qs['tie'] = q_tie
        for Q, qidx in qs.items():
            out[f'{P}_{Q}_Qsize'] = int(len(qidx))
            out[f'{P}_{Q}_equivQ'] = float(equiv[qidx].any())
            jj0 = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                       errA[qidx]))[0]])
            jj1 = select_s1(qidx, errA, size, seq, pred_w, ytr)
            out[f'{P}_{Q}_S0'] = float(equiv[jj0])
            out[f'{P}_{Q}_S1'] = float(equiv[jj1])
            if P == 'CP' and Q == 'eps0.02':
                out['prim_S0_idx'] = jj0; out['prim_S0_seq'] = int(seq[jj0])
                out['prim_S1_idx'] = jj1; out['prim_S1_seq'] = int(seq[jj1])
                inter = len(set(qidx.tolist()) & set(q_tie.tolist()))
                union = len(set(qidx.tolist()) | set(q_tie.tolist()))
                out['Qeps_tie_jaccard'] = inter / union if union else 1.0
                # kontrole na primarnoj celiji
                qpl = rng.choice(n, size=len(qidx), replace=False)
                out['placeboQ_equivQ'] = float(equiv[qpl].any())
                out['placeboQ_frac'] = len(qidx) / n
                jjr = int(rng.choice(qidx))
                out['blindS_sel'] = float(equiv[jjr])
                u = errA + 0.01 * size
                jjo = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                           u[qidx]))[0]])
                out['ONE_sel'] = float(equiv[jjo])
                # permutacija equiv oznaka (sinteticki)
                eqp = rng.permutation(equiv)
                out['perm_equivQ'] = float(eqp[qidx].any())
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


def get(reps_by_k, key, field):
    k, e, t = key
    return np.array([r['cells'][e][t][field] for r in reps_by_k[k]], float)


def boot_ratio_macro(reps_by_k, keys, num_f, den_f, B, rng):
    """Makro omjer: sredina stratumskih omjera; joint-rep po k.
    num_f/den_f: funkcije key->array po repu (brojnik/nazivnik sume)."""
    nums = {key: num_f(key) for key in keys}
    dens = {key: den_f(key) for key in keys}
    def macro(idx_by_k):
        vals = []
        for key in keys:
            idx = idx_by_k[key[0]]
            den = dens[key][idx].sum()
            vals.append(nums[key][idx].sum() / den if den > 0 else np.nan)
        return float(np.nanmean(vals))
    n = REPS
    est = macro({8: np.arange(n), 16: np.arange(n)})
    boots = np.empty(B)
    for b in range(B):
        boots[b] = macro({8: rng.integers(0, n, n),
                          16: rng.integers(0, n, n)})
    return est, [float(np.percentile(boots, 2.5)),
                 float(np.percentile(boots, 97.5))], boots


def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * pvals[idx]); adj[idx] = min(1.0, run)
    return adj


def main():
    global REPS
    quick = '--quick' in sys.argv
    reps_n = 4 if quick else REPS
    B = 200 if quick else B_BOOT
    print('CT-14A/B pilot AR184 stvarno prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache)); print(f'k={k} cache {len(reps)}')
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(run_rep,
                                      [(k, r) for r in todo[s:s + step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(reps, open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps_by_k[k] = [r for r in reps if r['rep'] < reps_n]
    REPS = reps_n
    keys = strata_keys()
    rng = np.random.default_rng(BASE + 777000)
    res = {'design': {'reps_per_k': reps_n, 'base': BASE, 'B_boot': B,
                      'primary': PRIMARY, 'wall': WALL,
                      'budgets': BUDGETS}}
    groups = {'primary': [x for x in keys if x[2] in PRIMARY],
              'wall': [x for x in keys if x[2] in WALL],
              'all': keys}
    # CT-14A: G i gen_ever po budzetu i grupi
    for gname, gkeys in groups.items():
        for b in BUDGETS:
            for fld in (f'G_{b}', f'gen_ever_{b}'):
                est, ci, _ = boot_ratio_macro(
                    reps_by_k, gkeys,
                    lambda key, f=fld: get(reps_by_k, key, f),
                    lambda key: np.ones(reps_n), B, rng)
                res[f'{gname}_{fld}'] = {'est': est, 'ci95': ci}
                print(f'{gname} {fld}={est:.4f} CI[{ci[0]:.4f},{ci[1]:.4f}]',
                      flush=True)
    # DeltaG 2x-1x po istini, Holm obitelj 8
    pvals, deltas = [], {}
    for t in TRUTHS:
        tkeys = [x for x in keys if x[2] == t]
        est, ci, boots = boot_ratio_macro(
            reps_by_k, tkeys,
            lambda key: get(reps_by_k, key, 'G_2.0')
            - get(reps_by_k, key, 'G_1.0'),
            lambda key: np.ones(reps_n), B, rng)
        p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        pvals.append(max(p, 1.0 / B)); deltas[t] = (est, ci)
    adj = holm(np.array(pvals))
    res['deltaG_2x_1x_by_truth'] = {}
    for i, t in enumerate(TRUTHS):
        est, ci = deltas[t]
        g1 = np.mean([get(reps_by_k, x, 'G_1.0').mean()
                      for x in keys if x[2] == t])
        g2 = np.mean([get(reps_by_k, x, 'G_2.0').mean()
                      for x in keys if x[2] == t])
        res['deltaG_2x_1x_by_truth'][t] = {
            'G1': float(g1), 'G2': float(g2), 'delta': est, 'ci95': ci,
            'holm_p': float(adj[i]),
            'wall_G1_lt_0.5': bool(g1 < 0.5),
            'rescue': bool(est >= 0.10 and ci[0] > 0),
            'wall_persists_G2_lt_0.5': bool(g2 < 0.5)}
        print(f'{t} G1={g1:.4f} G2={g2:.4f} dG={est:+.4f} '
              f'CI[{ci[0]:+.4f},{ci[1]:+.4f}] holm_p={adj[i]:.4f}',
              flush=True)
    # CT-14B primarna celija CP eps0.02 S1 + sekundarne
    cells = [('CP', 'eps0.02', 'S1'), ('CP', 'eps0.02', 'S0'),
             ('OFF', 'eps0.02', 'S1'), ('CP', 'eps0.01', 'S1'),
             ('CP', 'eps0.05', 'S1'), ('CP', 'tie', 'S1')]
    for P, Q, S in cells:
        for gname, gkeys in groups.items():
            if gname == 'all' and (P, Q, S) != cells[0]:
                continue
            G = np.mean([get(reps_by_k, x, 'G_1.0').mean() for x in gkeys])
            Aest, Aci, _ = boot_ratio_macro(
                reps_by_k, gkeys,
                lambda key: get(reps_by_k, key, f'{P}_{Q}_equivQ'),
                lambda key: get(reps_by_k, key, 'G_1.0'), B, rng)
            Sest, Sci, _ = boot_ratio_macro(
                reps_by_k, gkeys,
                lambda key: get(reps_by_k, key, f'{P}_{Q}_{S}'),
                lambda key: get(reps_by_k, key, f'{P}_{Q}_equivQ'),
                B, rng)
            sel = np.mean([get(reps_by_k, x, f'{P}_{Q}_{S}').mean()
                           for x in gkeys])
            lossG, lossA, lossS = 1 - G, G * (1 - Aest), G * Aest * (1 - Sest)
            tot = lossG + lossA + lossS
            shares = {'G': lossG / tot if tot else 0,
                      'A': lossA / tot if tot else 0,
                      'S': lossS / tot if tot else 0}
            res[f'{gname}_{P}_{Q}_{S}'] = {
                'G': float(G), 'A': Aest, 'A_ci95': Aci, 'S': Sest,
                'S_ci95': Sci, 'sel': float(sel),
                'GAS_product': float(G * Aest * Sest),
                'loss': {'G': float(lossG), 'A': float(lossA),
                         'S': float(lossS)}, 'shares': shares,
                'dominant': max(shares, key=shares.get)
                if max(shares.values()) > 0.5 else None}
            print(f'{gname} {P} {Q} {S}: G={G:.4f} A={Aest:.4f} '
                  f'CI[{Aci[0]:.4f},{Aci[1]:.4f}] S={Sest:.4f} '
                  f'CI[{Sci[0]:.4f},{Sci[1]:.4f}] sel={sel:.4f} '
                  f'GAS={G*Aest*Sest:.4f} shares='
                  f'{ {kk: round(vv,3) for kk,vv in shares.items()} }',
                  flush=True)
    # po stratumu primarna celija
    res['strata_primary_cell'] = {}
    for key in keys:
        g = get(reps_by_k, key, 'G_1.0')
        eq = get(reps_by_k, key, 'CP_eps0.02_equivQ')
        sel = get(reps_by_k, key, 'CP_eps0.02_S1')
        res['strata_primary_cell'][f'k{key[0]}_{key[1]}_{key[2]}'] = {
            'G': float(g.mean()),
            'A': float(eq.sum() / g.sum()) if g.sum() else None,
            'S': float(sel.sum() / eq.sum()) if eq.sum() else None,
            'sel': float(sel.mean()),
            'gen_ever': float(get(reps_by_k, key, 'gen_ever_1.0').mean())}
    for nm, v in res['strata_primary_cell'].items():
        print(nm, {kk: (round(vv, 4) if vv is not None else None)
                   for kk, vv in v.items()}, flush=True)
    # kontrole makro
    for fld in ('placeboQ_equivQ', 'placeboQ_frac', 'blindS_sel',
                'ONE_sel', 'perm_equivQ', 'Qeps_tie_jaccard',
                'pool_equiv_full'):
        res[fld + '_makro'] = float(np.mean(
            [get(reps_by_k, x, fld).mean() for x in keys]))
        print(fld, round(res[fld + '_makro'], 4), flush=True)
    # sinteticka kontrola estimatora (oznaceno)
    rngs = np.random.default_rng(BASE + 555)
    g_t, a_t, s_t, nn = 0.8, 0.7, 0.6, 200000
    gg = rngs.random(nn) < g_t
    aa = gg & (rngs.random(nn) < a_t)
    ss = aa & (rngs.random(nn) < s_t)
    res['synthetic_estimator_check'] = {
        'true': [g_t, a_t, s_t],
        'est': [float(gg.mean()), float(aa.sum() / gg.sum()),
                float(ss.sum() / aa.sum())],
        'sel': float(ss.mean()), 'product': float(g_t * a_t * s_t)}
    print('synthetic', res['synthetic_estimator_check'], flush=True)
    chk = run_rep((8, 0))
    res['determinism_rep0_k8'] = bool(
        chk['cells'] == reps_by_k[8][0]['cells'])
    print('determinism', res['determinism_rep0_k8'], flush=True)
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_ct14_pilot.json', 'w'),
                  indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
