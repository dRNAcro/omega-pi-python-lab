#!/usr/bin/env python3
"""
CT-16 Rev B MINIMAL REALIZATION pilot. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. AR191 odobren protokol, AR190 zahtjevi.

IMPLEMENTACIJE ZAKLJUCANE PRIJE ISHODA:
FULL: standardna beam pretraga, pool top-beam minsz reps,
  CP score errA+0.10*cp, Q eps0.02, S1 proxy RA. Budzet B=1.0.
K1 Err+EC (PARCIJALNA, nema vlastiti generator; frozen-pool
  realizacija, u end-to-end rezimu generator je FULL-ov i to se
  oznacava): start najjednostavniji kandidat argmin(size,errA,seq)
  (quick je pokazao da start od globalnog minimuma cini EC
  degeneriranim; ispravljeno PRIJE pune izvedbe, kriteriji
  nepromijenjeni); Err=errA; EC korak:
  medju kandidatima s vmask Hamming<=1 od trenutnog bira
  argmin(errA+0.005*size), do 20 koraka/stabilizacije.
  Bez FULL CP/Q/S1. Ablacija K1_noEC = samo start.
K2 G+R+S (puna, jednostavnija): vlastita pretraga beam/2
  (budzet 0.5), R=OFF errA, Q eps0.02, S=argmin(errA,size,seq).
  Frozen varijanta: OFF+S0 na FULL poolu. Nije FULL bez oznaka:
  drugi beam, drugi ranking, drugi selektor.
K3 relacijsko-korektivna (generator standardan, selekcija
  relacijska): rel(c)=Hamming(pred_c,pred_leader_err)/ntr,
  score=errA+0.05*rel, argmin. Bez CP/Q/S1.
  Ablacija K3_null: rel permutiran medju kandidatima
  (deterministicki seed po celiji), marginale ocuvane.
K4 dinamicka kontinuiteta (generator standardan): stanje =
  vmask prethodno odabranog kandidata, nosi se preko 8 istina
  fiksnim redom unutar rep/env/beam; score=CPscore
  -0.02*Jaccard(vmask,stanje), argmin u Q_CP; pocetno stanje
  prazno. Ablacije: K4_reset stanje prazno svaka istina;
  K4_swap stanje iz suprotne okoline (K4_A slijed).
ONE kontrola argmin(errA+0.01*size) cijeli pool.
BLIND argmin(size,seq). NULLCP: cp permutiran, Q+S1 kao FULL.
Svi bez EQ u konstrukciji; EQ samo evaluacija.
Budzeti: FULL B=1.0 beam; K2 B=0.5; K1 pool-only (generator
  tudji, parcijalna); K3/K4 B=1.0 generator + selekcija.
Minimalnost M=(D,C,B) deklarirano: FULL(5,5,1.0) K1(2,2,pool)
  K2(3,3,0.5) K3(3,3,1.0) K4(4,4,1.0) ONE(1,1,pool).
  Parcijalni poredak, bez tezina.

DIZAJN: 200 rep/k fiksni, k8 BEAM128/k16 BEAM512, svjezi
upareni seedovi BASE=2026152000, primarne+zidne istine,
OLD/NEW, beam1x/2x, 32 stratuma. FROZEN i END-TO-END
odvojene presude (razlikuju se samo K2; K1 parcijalna).
Primarno po rezimu: DeltaSELj makro ravnomjerno preko
stratuma i beamova, 4 kontrasta, Holm TOST +-0.05
(ekvivalencija: Holm-prilagodeni TOST p<0.05 iz bootstrap
raspodjele; izvjestava se 95% CI i 97.5% simultani interval).
Sekundarno G/A/S i LG/LA/LS (SEL u A u G; A=equiv u
vlastitom eps0.02 consideration setu kandidata po njegovom
scoreu, unija s pickom; quick artefakt A=G za pool-wide
kandidate ispravljen prije pune izvedbe), tolerancija |DeltaL|<=0.05
svaka komponenta. Stratum guardrail: min stratum DeltaSEL
>= -0.10. Joint-rep bootstrap B=10000. Bez sekvencijalnog
povecanja.
STOP-0 invalid; STOP-1 non-equivalent/not established;
STOP-2 equivalent not minimal (dominiran/slozeniji/parcijalan
u end-to-end); STOP-3 minimally sufficient within tested
class; STOP-4 unidentified. Nikad unique minimal core.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/ct15c-pilot')
import test_ct15c_pilot as C15
BASE = 2026152000
C15.BASE = BASE; C15.M.BASE = BASE; C15.M.CT13.BASE = BASE
M, CT10, CT11, CT13, CT8 = C15.M, C15.CT10, C15.CT11, C15.CT13, C15.CT8
REPS = 200; B_BOOT = 10000; DELTA = 0.05; GUARD = -0.10
PRIMARY, WALL, TRUTHS, ENVS, BEAMS = (C15.PRIMARY, C15.WALL,
                                      C15.TRUTHS, C15.ENVS, C15.BEAMS)
HERE = os.path.dirname(os.path.abspath(__file__))
CANDS = ['K1', 'K2', 'K3', 'K4']
VARIANTS = ['FULL', 'K1', 'K1_noEC', 'K2', 'K3', 'K3_null',
            'K4', 'K4_reset', 'K4_swap', 'ONE', 'BLIND', 'NULLCP']
POP32 = np.array([bin(i).count('1') for i in range(256)], np.int32)


def pop32(a):
    return POP32[a.astype(np.uint32).view(np.uint8).reshape(-1, 4)].sum(1)


def pool_arrays(k, truth, d, acorr, beam, S):
    nc = CT10.TRUTHS[truth][0]; n_vars = nc + k
    TT = sum(v << i for i, v in enumerate(CT10.TT[truth]))
    causal = (1 << nc) - 1
    is_eq = (S['tt'] == TT) & ((S['vmask'] & ~np.uint32(causal)) == 0)
    ne = len(S['scores']); off, cnt, reps = (S['rep_off'],
                                             S['rep_cnt'], S['reps'])
    order = np.lexsort((np.arange(ne), S['scores']))
    retained = order[:min(beam, ne)]
    seq_arr = S['node_arrs'][6]
    cand_entry, cand_node = [], []
    for i in retained:
        nodes_i = reps[off[i]:off[i] + cnt[i]]
        for n in sorted((int(x) for x in nodes_i),
                        key=lambda x: int(seq_arr[x])):
            cand_entry.append(int(i)); cand_node.append(n)
    ce = np.array(cand_entry); cn = np.array(cand_node)
    ntr = M.CT13.M.N_TRAIN
    ym_w = np.array(C15._words(d['ym']), dtype=np.uint64)
    masks = S['masks'][ce]
    errA = C15.popcount64(masks ^ ym_w) / ntr
    size = S['node_arrs'][5][cn].astype(float)
    seq = seq_arr[cn].astype(np.int64)
    equiv = is_eq[cn]; vms = S['vmask'][cn]
    uniq, inv = np.unique(vms, return_inverse=True)
    cp_u = np.zeros(len(uniq))
    for j, vm in enumerate(uniq):
        vs = [x for x in range(n_vars) if int(vm) >> x & 1]
        cp_u[j] = float(np.mean([acorr[x] for x in vs])) if vs else 0.0
    return dict(errA=errA, size=size, seq=seq, equiv=equiv, vms=vms,
                cp=cp_u[inv], masks=masks, ntr=ntr)


def q_of(score, seq):
    leader = int(np.lexsort((seq, score))[0])
    return np.where(score <= score[leader] + 0.02)[0]


def metrics(P, pick, qidx):
    G = float(P['equiv'].any())
    A = float(P['equiv'][qidx].any()) if qidx is not None else G
    SEL = float(P['equiv'][pick])
    return G, A, SEL


def eval_variants(k, rep, truth, env, beam_mult, P, ytr, k2pool=None):
    """Returns dict variant->(G,A,SEL) for frozen; K2 e2e separate.
    K4 handled later (state), placeholder None."""
    errA, size, seq, cp = P['errA'], P['size'], P['seq'], P['cp']
    out = {}
    sc_cp = errA + 0.10 * cp
    q_cp = q_of(sc_cp, seq)
    pick_full = C15.select_s1(q_cp, errA, size, seq, P['masks'], ytr)
    out['FULL'] = metrics(P, pick_full, q_cp)
    # K1 Err+EC graph correction
    base_sc = errA + 0.005 * size
    q_k1 = q_of(base_sc, seq)
    cur = int(np.lexsort((seq, errA, size))[0])
    out['K1_noEC'] = metrics(P, cur, np.union1d(q_k1, [cur]))
    for _ in range(20):
        nb = np.where(pop32(P['vms'] ^ np.uint32(P['vms'][cur])) <= 1)[0]
        nxt = int(nb[np.lexsort((seq[nb], base_sc[nb]))[0]])
        if nxt == cur:
            break
        cur = nxt
    out['K1'] = metrics(P, cur, np.union1d(q_k1, [cur]))
    # K2 frozen OFF+S0
    q_off = q_of(errA, seq)
    pick_k2 = int(q_off[np.lexsort((seq[q_off], size[q_off],
                                    errA[q_off]))[0]])
    out['K2'] = metrics(P, pick_k2, q_off)
    # K3 relational
    leader = int(np.lexsort((seq, errA))[0])
    rel = C15.popcount64(P['masks'] ^ P['masks'][leader]) / P['ntr']
    sc_k3 = errA + 0.05 * rel
    pick_k3 = int(np.lexsort((seq, sc_k3))[0])
    out['K3'] = metrics(P, pick_k3, q_of(sc_k3, seq))
    rng = np.random.default_rng(
        BASE + rep * 100003 + k * 1009 + beam_mult * 101 +
        TRUTHS.index(truth) * 17 + ENVS.index(env))
    rel_p = rel[rng.permutation(len(rel))]
    sc_null = errA + 0.05 * rel_p
    pick_null = int(np.lexsort((seq, sc_null))[0])
    out['K3_null'] = metrics(P, pick_null, q_of(sc_null, seq))
    # ONE, BLIND
    sc_one = errA + 0.01 * size
    out['ONE'] = metrics(P, int(np.lexsort((seq, sc_one))[0]),
                         q_of(sc_one, seq))
    pick_blind = int(np.lexsort((seq, size))[0])
    out['BLIND'] = metrics(P, pick_blind, np.array([pick_blind]))
    # NULLCP
    cp_p = cp[rng.permutation(len(cp))]
    sc_n = errA + 0.10 * cp_p
    q_n = q_of(sc_n, seq)
    pick_n = C15.select_s1(q_n, errA, size, seq, P['masks'], ytr)
    out['NULLCP'] = metrics(P, pick_n, q_n)
    return out, q_cp, sc_cp


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 3, 4)}
    cells = {e: {} for e in ENVS}
    # store K4 needs per env/beam/truth
    k4store = {}
    for env in ENVS:
        for truth in TRUTHS:
            nc = CT10.TRUTHS[truth][0]
            d, envB, Xtr, ytr, evals, decoy = CT10.dataset(
                k, truth, env, draws[nc])
            acorr = CT11.acorr_of(d, nc + k)
            n_vars = nc + k
            cell = {}
            for bm in BEAMS:
                beam = CT13.BEAMS[k] * bm
                S = C15.search_mode(d, n_vars, beam, acorr, 0,
                                    expanded=False, nc=nc)
                P = pool_arrays(k, truth, d, acorr, beam, S)
                frozen, q_cp, sc_cp = eval_variants(
                    k, rep, truth, env, bm, P, ytr)
                # K2 end-to-end: beam/2 own search
                beam2 = max(1, beam // 2)
                S2 = C15.search_mode(d, n_vars, beam2, acorr, 0,
                                     expanded=False, nc=nc)
                P2 = pool_arrays(k, truth, d, acorr, beam2, S2)
                q2 = q_of(P2['errA'], P2['seq'])
                pick2 = int(q2[np.lexsort(
                    (P2['seq'][q2], P2['size'][q2],
                     P2['errA'][q2]))[0]])
                k2_e2e = metrics(P2, pick2, q2)
                for regime in ('frozen', 'e2e'):
                    for v, (G, A, SEL) in frozen.items():
                        if regime == 'e2e' and v == 'K2':
                            G, A, SEL = k2_e2e
                        pre = f'b{bm}_{regime}_{v}_'
                        cell[pre + 'G'] = G; cell[pre + 'A'] = A
                        cell[pre + 'SEL'] = SEL
                k4store[(env, bm, truth)] = (P, q_cp, sc_cp)
            cells[env][truth] = cell
    # K4 state sequences
    for bm in BEAMS:
        states_A = {}
        for env in ENVS:
            state = np.uint32(0); seq_states = []
            for truth in TRUTHS:
                P, q_cp, sc_cp = k4store[(env, bm, truth)]
                seq_states.append(state)
                pick = k4_pick(P, q_cp, sc_cp, state)
                state = np.uint32(P['vms'][pick])
            states_A[env] = seq_states
        for env in ENVS:
            other = 'NEW' if env == 'OLD' else 'OLD'
            for ti, truth in enumerate(TRUTHS):
                P, q_cp, sc_cp = k4store[(env, bm, truth)]
                for v, state in (('K4', states_A[env][ti]),
                                 ('K4_reset', np.uint32(0)),
                                 ('K4_swap', states_A[other][ti])):
                    pick = k4_pick(P, q_cp, sc_cp, state)
                    G, A, SEL = metrics(P, pick, q_cp)
                    for regime in ('frozen', 'e2e'):
                        pre = f'b{bm}_{regime}_{v}_'
                        cells[env][truth][pre + 'G'] = G
                        cells[env][truth][pre + 'A'] = A
                        cells[env][truth][pre + 'SEL'] = SEL
    return {'k': k, 'rep': rep, 'cells': cells}


def k4_pick(P, q_cp, sc_cp, state):
    if state == 0:
        bonus = np.zeros(len(q_cp))
    else:
        inter = pop32(P['vms'][q_cp] & state).astype(float)
        union = pop32(P['vms'][q_cp] | state).astype(float)
        bonus = 0.02 * np.where(union > 0, inter / np.maximum(union, 1), 0)
    vals = sc_cp[q_cp] - bonus
    return int(q_cp[np.lexsort((P['seq'][q_cp], vals))[0]])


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
    print('CT-16 Rev B minimal realization AR191 stvarno prijedlog '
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
    keys = [(k, e, t) for k in (8, 16) for e in ENVS for t in TRUTHS]
    fields = sorted(reps_by_k[8][0]['cells']['OLD']['AND2'].keys())
    F = {f: np.array([[r['cells'][e][t][f] for r in reps_by_k[k]]
                      for (k, e, t) in keys], float) for f in fields}
    rng = np.random.default_rng(BASE + 888000)
    counts = {}
    for k in (8, 16):
        idx = rng.integers(0, reps_n, size=(B, reps_n))
        c = np.zeros((B, reps_n))
        for b in range(B):
            c[b] = np.bincount(idx[b], minlength=reps_n)
        counts[k] = c / reps_n
    k_of = np.array([x[0] for x in keys])
    boot = {}
    for f in fields:
        bm_ = np.empty((len(keys), B))
        for k in (8, 16):
            rows = np.where(k_of == k)[0]
            bm_[rows] = F[f][rows] @ counts[k].T
        boot[f] = bm_

    def macro_boot(field_list, rows):
        est = np.mean([F[f][rows].mean() for f in field_list])
        boots = np.mean([boot[f][rows].mean(axis=0)
                         for f in field_list], axis=0)
        return float(est), boots

    def ci(boots, lo=2.5, hi=97.5):
        return [float(np.percentile(boots, lo)),
                float(np.percentile(boots, hi))]

    allrows = list(range(len(keys)))
    res = {'design': {'reps_per_k': reps_n, 'base': BASE, 'B_boot': B,
                      'delta': DELTA, 'guardrail': GUARD,
                      'primary': PRIMARY, 'wall': WALL}}
    table, contrasts = {}, {}
    for regime in ('frozen', 'e2e'):
        for v in VARIANTS:
            row = {}
            for metric in ('G', 'A', 'SEL'):
                est, boots = macro_boot(
                    [f'b{bm}_{regime}_{v}_{metric}' for bm in BEAMS],
                    allrows)
                row[metric] = est; row[metric + '_ci95'] = ci(boots)
            row['LG'] = 1 - row['G']; row['LA'] = row['G'] - row['A']
            row['LS'] = row['A'] - row['SEL']
            table[f'{regime}_{v}'] = row
            print(f"{regime} {v}: G={row['G']:.4f} A={row['A']:.4f} "
                  f"SEL={row['SEL']:.4f} LG={row['LG']:.4f} "
                  f"LA={row['LA']:.4f} LS={row['LS']:.4f}", flush=True)
        # contrasts vs FULL
        for v in VARIANTS[1:]:
            for metric in ('SEL', 'G', 'A'):
                ests, boots_list = [], []
                for bm in BEAMS:
                    f1 = f'b{bm}_{regime}_{v}_{metric}'
                    f0 = f'b{bm}_{regime}_FULL_{metric}'
                    ests.append((F[f1] - F[f0]).mean())
                    boots_list.append((boot[f1] - boot[f0]).mean(axis=0))
                est = float(np.mean(ests)); boots = np.mean(boots_list, 0)
                p_diff = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
                p_tost = max((boots <= -DELTA).mean(),
                             (boots >= DELTA).mean())
                contrasts[f'{regime}_{v}-FULL_{metric}'] = {
                    'delta': est, 'ci95': ci(boots),
                    'ci90': ci(boots, 5, 95),
                    'ci975sim': ci(boots, 1.25, 98.75),
                    'p_diff': float(max(p_diff, 1.0 / B)),
                    'p_tost_raw': float(max(p_tost, 1.0 / B))}
        fam = [f'{regime}_{v}-FULL_SEL' for v in CANDS]
        adj_tost = holm(np.array([contrasts[f]['p_tost_raw']
                                  for f in fam]))
        adj_diff = holm(np.array([contrasts[f]['p_diff'] for f in fam]))
        for f, at, ad in zip(fam, adj_tost, adj_diff):
            contrasts[f]['holm_tost_p'] = float(at)
            contrasts[f]['holm_diff_p'] = float(ad)
    res['table'] = table; res['contrasts'] = contrasts
    # stratum guardrail + robustness
    guard, robust = {}, {}
    for regime in ('frozen', 'e2e'):
        for v in CANDS:
            deltas = []
            for i, (k, e, t) in enumerate(keys):
                d = np.mean([F[f'b{bm}_{regime}_{v}_SEL'][i].mean() -
                             F[f'b{bm}_{regime}_FULL_SEL'][i].mean()
                             for bm in BEAMS])
                deltas.append((float(d), f'k{k}_{e}_{t}'))
            deltas.sort()
            guard[f'{regime}_{v}'] = {'min_delta': deltas[0][0],
                                      'min_stratum': deltas[0][1],
                                      'pass': bool(deltas[0][0] >= GUARD)}
            for gname, rows in (
                    ('OLD', [i for i, x in enumerate(keys) if x[1] == 'OLD']),
                    ('NEW', [i for i, x in enumerate(keys) if x[1] == 'NEW']),
                    ('primary', [i for i, x in enumerate(keys)
                                 if x[2] in PRIMARY]),
                    ('wall', [i for i, x in enumerate(keys)
                              if x[2] in WALL]),
                    ('k8', [i for i, x in enumerate(keys) if x[0] == 8]),
                    ('k16', [i for i, x in enumerate(keys) if x[0] == 16])):
                est = np.mean([(F[f'b{bm}_{regime}_{v}_SEL'][rows] -
                                F[f'b{bm}_{regime}_FULL_SEL'][rows]).mean()
                               for bm in BEAMS])
                robust[f'{regime}_{v}_{gname}'] = float(est)
    res['guardrail'] = guard; res['robustness'] = robust
    # ablacije
    abl = {}
    for regime in ('frozen', 'e2e'):
        for a, b in (('K1', 'K1_noEC'), ('K3', 'K3_null'),
                     ('K4', 'K4_reset'), ('K4', 'K4_swap'),
                     ('FULL', 'NULLCP'), ('K1', 'ONE'), ('K2', 'ONE'),
                     ('K3', 'ONE'), ('K4', 'ONE')):
            ests, boots_list = [], []
            for bm in BEAMS:
                f1 = f'b{bm}_{regime}_{a}_SEL'
                f0 = f'b{bm}_{regime}_{b}_SEL'
                ests.append((F[f1] - F[f0]).mean())
                boots_list.append((boot[f1] - boot[f0]).mean(axis=0))
            boots = np.mean(boots_list, 0)
            abl[f'{regime}_{a}-{b}_SEL'] = {
                'delta': float(np.mean(ests)), 'ci95': ci(boots)}
            print(f"abl {regime} {a}-{b} dSEL={np.mean(ests):+.4f} "
                  f"CI[{ci(boots)[0]:+.4f},{ci(boots)[1]:+.4f}]",
                  flush=True)
    res['ablations'] = abl
    # STOP presude
    complexity = {'FULL': (5, 5, 1.0), 'K1': (2, 2, 0.0),
                  'K2': (3, 3, 0.5), 'K3': (3, 3, 1.0),
                  'K4': (4, 4, 1.0), 'ONE': (1, 1, 0.0)}
    verdicts = {}
    for regime in ('frozen', 'e2e'):
        equiv = {}
        for v in CANDS:
            c = contrasts[f'{regime}_{v}-FULL_SEL']
            equiv[v] = bool(c['holm_tost_p'] < 0.05)
        for v in CANDS:
            c = contrasts[f'{regime}_{v}-FULL_SEL']
            dL = {comp: table[f'{regime}_{v}'][comp] -
                  table[f'{regime}_FULL'][comp]
                  for comp in ('LG', 'LA', 'LS')}
            gas_ok = all(abs(x) <= DELTA for x in dL.values())
            if not equiv[v]:
                # non-equivalent vs not established
                lo, hi = c['ci95']
                if hi < -DELTA or lo > DELTA:
                    verdict = 'STOP-1_NON_EQUIVALENT'
                elif c['ci975sim'][0] > -DELTA and \
                        c['ci975sim'][1] < DELTA:
                    verdict = 'STOP-4_UNIDENTIFIED_TOST_HOLM'
                else:
                    verdict = 'STOP-1_NOT_ESTABLISHED'
            elif regime == 'e2e' and v == 'K1':
                verdict = 'STOP-2_EQUIVALENT_NOT_MINIMAL_PARTIAL'
            elif not gas_ok:
                verdict = 'STOP-2_EQUIVALENT_SEL_GAS_NOT_PRESERVED'
            elif not guard[f'{regime}_{v}']['pass']:
                verdict = 'STOP-2_EQUIVALENT_GUARDRAIL_FAIL'
            else:
                # dominacija: drugi ekvivalentan kandidat strogo
                # jednostavniji u svim komponentama M
                dominated = any(
                    equiv[u] and u != v and
                    all(complexity[u][i] <= complexity[v][i]
                        for i in range(3)) and
                    any(complexity[u][i] < complexity[v][i]
                        for i in range(3))
                    for u in CANDS)
                verdict = ('STOP-2_EQUIVALENT_DOMINATED' if dominated
                           else 'STOP-3_MINIMALLY_SUFFICIENT_WITHIN_'
                                'TESTED_CLASS')
            verdicts[f'{regime}_{v}'] = {
                'verdict': verdict, 'equivalent_tost_holm': equiv[v],
                'deltaSEL': c['delta'], 'ci95': c['ci95'],
                'ci975sim': c['ci975sim'],
                'holm_tost_p': c['holm_tost_p'],
                'holm_diff_p': c['holm_diff_p'],
                'dLG': dL['LG'], 'dLA': dL['LA'], 'dLS': dL['LS'],
                'gas_preserved': bool(gas_ok),
                'guardrail': guard[f'{regime}_{v}']}
            print(f"{regime} {v}: dSEL={c['delta']:+.4f} "
                  f"CI95[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] "
                  f"CI975[{c['ci975sim'][0]:+.4f},"
                  f"{c['ci975sim'][1]:+.4f}] "
                  f"holmTOST={c['holm_tost_p']:.4f} "
                  f"dL=({dL['LG']:+.3f},{dL['LA']:+.3f},{dL['LS']:+.3f}) "
                  f"guard={guard[f'{regime}_{v}']['min_delta']:+.3f} "
                  f"-> {verdict}", flush=True)
    res['verdicts'] = verdicts
    for regime in ('frozen', 'e2e'):
        for v in CANDS:
            print('rob', regime, v,
                  {g: round(robust[f'{regime}_{v}_{g}'], 4)
                   for g in ('OLD', 'NEW', 'primary', 'wall',
                             'k8', 'k16')}, flush=True)
    chk = run_rep((8, 0))
    hard = {'determinism_rep0_k8': bool(
                chk['cells'] == reps_by_k[8][0]['cells']),
            'reps_k8': len(reps_by_k[8]), 'reps_k16': len(reps_by_k[16]),
            'eq_leak_by_construction': 'none: err/size/seq/mask/'
                                       'vmask/state only',
            'k1_partial': True}
    hard['valid'] = bool(hard['determinism_rep0_k8'] and
                         hard['reps_k8'] == reps_n and
                         hard['reps_k16'] == reps_n)
    res['hard_stop'] = hard
    print('hard_stop', hard, flush=True)
    res['strata'] = {}
    for i, (k, e, t) in enumerate(keys):
        res['strata'][f'k{k}_{e}_{t}'] = {
            f'b{bm}_{regime}_{v}_SEL': float(
                F[f'b{bm}_{regime}_{v}_SEL'][i].mean())
            for bm in BEAMS for regime in ('frozen', 'e2e')
            for v in VARIANTS}
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_ct16_revb_pilot.json',
                            'w'), indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
