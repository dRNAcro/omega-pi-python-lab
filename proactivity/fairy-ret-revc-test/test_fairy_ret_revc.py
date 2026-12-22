#!/usr/bin/env python3
"""
FAIRY-RET Rev C. STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON.
Kanon REF v0.9.7, AR199 odobrenje, kontekst AR195-AR198.
Manifest zakljucan prije izvedbe: manifest_zakljucan.json
(lambda0=0.05, a0=0.05, alpha=0.25, memorija 64/istina,
F = ponasanje na 64 fiksne neoznacene referentne
konfiguracije, d = mean|M-F|/2, Score=-RAvals+lambda0*d,
tie seq). 200 rep/k fiksni, svjezi seedovi BASE=2026156000,
beam1x, primarne+zidne istine, OLD/NEW pocetna okolina.
S: 4 ciklusa akumulacije M<-0.75M+0.25F(pick_t),
F-M POOL_S1 fairy (40 cistih oznaka/ciklus, ukupno 160),
N-M POOL_S1 neutral random-keep iste velicine,
V0-M bazni Q S1 pick; intervencija samo na kolapsu
|Q_CP|>=20, inace pick_t=bazni. M zamrznut u W/R.
W1/W2 svjeze celije ista okolina, R1/R2 svjeze celije
okrenuta okolina, bez vile/oznaka/EQ, identicna
selekcijska arhitektura sva tri kraka.
Primarno: 4 W kontrasta F-M-N-M i F-M-V0-M x W1/W2,
PASS iff min prilagodjena donja CI > +0.02, Holm 4.
Sekundarno: memorijska ablacija (learned vs M=0),
diferencijalna ablacija, aktivacija P(pick(M)!=pick(0)),
R kontrasti (potvrdni samo ako W PASS), OLD guardrail.
STOP S1-S6 po manifestu. Joint-rep bootstrap B=10000.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/fairy2-revb-test')
import test_fairy2_revb as F2

BASE = 2026156000
F2.BASE = BASE; F2.C16.BASE = BASE; F2.C16.C15.BASE = BASE
F2.C16.C15.M.BASE = BASE; F2.C16.C15.M.CT13.BASE = BASE
CT10, CT11, CT13, C15, C16 = F2.CT10, F2.CT11, F2.CT13, F2.C15, F2.C16
REPS = 200; B_BOOT = 10000; Q_COLLAPSE = 20; FAIRY_N = 40
CYCLES = 4; ALPHA = 0.25; LAMBDA0 = 0.05; A0 = 0.05
DELTA = 0.02; GUARD = -0.02
PRIMARY, WALL, TRUTHS, ENVS = F2.PRIMARY, F2.WALL, F2.TRUTHS, F2.ENVS
HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ['FM', 'NM', 'V0M']
PHASE_OFF = {'S': 0, 'W1': 1000, 'W2': 2000, 'R1': 3000, 'R2': 4000}
FULL64 = (1 << 64) - 1


_REF_CACHE = {}


def ref_masks(k, nc):
    """64 referentne konfiguracije -> maska po varijabli."""
    if (k, nc) in _REF_CACHE:
        return _REF_CACHE[(k, nc)]
    rng = np.random.default_rng(2026155000 + k * 100 + nc)
    X = rng.integers(0, 2, size=(64, nc + k))
    masks = []
    for v in range(nc + k):
        m = 0
        for j in range(64):
            if X[j, v]:
                m |= 1 << j
        masks.append(m)
    _REF_CACHE[(k, nc)] = masks
    return masks


def pool_arrays2(k, truth, d, acorr, beam, S):
    """C16.pool_arrays + cand_node (za F evaluaciju)."""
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
    ntr = C15.M.CT13.M.N_TRAIN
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
                cp=cp_u[inv], masks=masks, ntr=ntr, cn=cn)


def node_masks64(S, k, nc, nodes):
    """F maske (uint64 bitovi preko 64 ref) za zadane cvorove."""
    op, left, right, var, neg = [S['node_arrs'][i] for i in range(5)]
    refs = ref_masks(k, nc)
    memo = {}
    sys.setrecursionlimit(100000)

    def solve(n):
        r = memo.get(n)
        if r is not None:
            return r
        o = int(op[n])
        if o == 0:
            m = refs[int(var[n])]
            if neg[n]:
                m ^= FULL64
        elif o == 3:
            m = solve(int(left[n])) ^ FULL64
        elif o == 1:
            m = solve(int(left[n])) & solve(int(right[n]))
        else:
            m = solve(int(left[n])) | solve(int(right[n]))
        memo[n] = m
        return m

    return [solve(int(n)) for n in nodes]


def f_vec(mask64):
    bits = np.array([(mask64 >> j) & 1 for j in range(64)], float)
    return 2.0 * bits - 1.0


def f_matrix(masks64):
    arr = np.array(masks64, dtype=np.uint64)
    bits = ((arr[:, None] >> np.arange(64, dtype=np.uint64)[None, :])
            & np.uint64(1)).astype(float)
    return 2.0 * bits - 1.0


def make_cell(k, rep, truth, env, phase):
    nc = CT10.TRUTHS[truth][0]
    draws = CT10.base_draws(k, rep + PHASE_OFF[phase], nc, BASE)
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    beam = CT13.BEAMS[k]
    S = C15.search_mode(d, nc + k, beam, acorr, 0, expanded=False, nc=nc)
    P = pool_arrays2(k, truth, d, acorr, beam, S)
    sc = P['errA'] + 0.10 * P['cp']
    q = C16.q_of(sc, P['seq'])
    vals_q, veto_q = F2.s1_vals(P, q, ytr)
    p0 = F2.pick_argmax(vals_q, P['seq'][q], veto_q)
    pick0 = int(q[p0]) if p0 is not None else \
        int(q[np.lexsort((P['seq'][q], P['errA'][q]))[0]])
    TT = np.array(CT10.TT[truth])
    cidx = sum(Xtr[:, v].astype(int) << v for v in range(nc))
    clean_y = TT[cidx].astype(int)
    return dict(P=P, S=S, q=q, vals_q=vals_q, veto_q=veto_q,
                pick0=pick0, ytr=ytr, clean_y=clean_y, nc=nc,
                collapse=float(len(q) >= Q_COLLAPSE))


def mem_pick(cell, M):
    """W/R identicna arhitektura; M=None -> ablacija M=0."""
    P, q = cell['P'], cell['q']
    if M is None:
        dvec = np.full(len(q), 0.5)
    else:
        if 'Fm_q' not in cell:
            cell['Fm_q'] = f_matrix(node_masks64(
                cell['S'], cell['k'], cell['nc'], P['cn'][q]))
        dvec = np.abs(cell['Fm_q'] - M[None, :]).mean(axis=1) / 2.0
    score = -cell['vals_q'] + LAMBDA0 * dvec
    order = np.lexsort((P['seq'][q], score))
    for idx in order:
        if not cell['veto_q'][idx]:
            return int(q[idx])
    return int(q[order[0]])


def run_rep(args):
    k, rep = args
    cells = {e: {} for e in ENVS}
    for env in ENVS:
        other = 'NEW' if env == 'OLD' else 'OLD'
        for truth in TRUTHS:
            out = {}
            # --- S faza: akumulacija ---
            cell = make_cell(k, rep, truth, env, 'S'); cell['k'] = k
            P = cell['P']
            out['collapse'] = cell['collapse']
            out['Qsize'] = float(len(cell['q']))
            out['pool_n'] = float(len(P['errA']))
            G, A, _ = C16.metrics(P, cell['pick0'], cell['q'])
            out['G'] = G; out['A'] = A
            out['empty_keep'] = 0.0; out['keep_mismatch'] = 0.0
            M = {a: np.zeros(64) for a in ARMS}
            rng = np.random.default_rng(
                BASE + rep * 100003 + k * 1009 +
                TRUTHS.index(truth) * 17 + ENVS.index(env))
            pool = np.arange(len(P['errA']))
            s_sel = {a: [] for a in ARMS}
            for cyc in range(CYCLES):
                picks = {}
                if cell['collapse']:
                    idx = np.sort(rng.choice(len(cell['clean_y']),
                                             FAIRY_N, replace=False))
                    fe = F2.fairy_err(P, pool, cell['clean_y'], idx)
                    keep_f = pool[fe <= fe.min() + 0.025]
                    if len(keep_f) == 0:
                        out['empty_keep'] = 1.0; keep_f = pool[:1]
                    keep_n = np.sort(rng.choice(pool, size=len(keep_f),
                                                replace=False))
                    if len(keep_n) != len(keep_f):
                        out['keep_mismatch'] = 1.0
                    for arm, keep in (('FM', keep_f), ('NM', keep_n)):
                        vals, veto = F2.s1_vals(P, keep, cell['ytr'])
                        p = F2.pick_argmax(vals, P['seq'][keep], veto)
                        picks[arm] = int(keep[p]) if p is not None else \
                            int(keep[np.lexsort(
                                (P['seq'][keep], P['errA'][keep]))[0]])
                else:
                    picks['FM'] = picks['NM'] = cell['pick0']
                picks['V0M'] = cell['pick0']
                masks64 = node_masks64(cell['S'], k, cell['nc'],
                                       [P['cn'][picks[a]] for a in ARMS])
                for a, m64 in zip(ARMS, masks64):
                    M[a] = (1 - ALPHA) * M[a] + ALPHA * f_vec(m64)
                    s_sel[a].append(float(P['equiv'][picks[a]]))
            for a in ARMS:
                out[f'S_{a}_SEL'] = float(np.mean(s_sel[a]))
                out[f'Mnorm_{a}'] = float(np.linalg.norm(M[a]))
            out['S_base_SEL'] = float(P['equiv'][cell['pick0']])
            # --- W/R faze: zamrznut M, svjeze celije ---
            for phase, penv in (('W1', env), ('W2', env),
                                ('R1', other), ('R2', other)):
                c2 = make_cell(k, rep, truth, penv, phase); c2['k'] = k
                P2 = c2['P']
                pick_abl = mem_pick(c2, None)
                out[f'{phase}_ABL_SEL'] = float(P2['equiv'][pick_abl])
                out[f'{phase}_collapse'] = c2['collapse']
                for a in ARMS:
                    pk = mem_pick(c2, M[a])
                    out[f'{phase}_{a}_SEL'] = float(P2['equiv'][pk])
                    out[f'{phase}_{a}_act'] = float(pk != pick_abl)
            cells[env][truth] = out
    return {'k': k, 'rep': rep, 'cells': cells}


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    B = 500 if quick else B_BOOT
    print('FAIRY-RET Rev C stvarno prijedlog nije kanon' +
          (' [QUICK]' if quick else ''), flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache)); print(f'k={k} cache {len(reps)}')
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4')),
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
    det = run_rep((8, 0))
    det_ok = det['cells'] == reps_by_k[8][0]['cells']
    print('determinism', det_ok, flush=True)
    keys = [(k, e, t) for k in (8, 16) for e in ENVS for t in TRUTHS]
    fields = sorted(reps_by_k[8][0]['cells']['OLD'][TRUTHS[0]].keys())
    F = {f: np.array([[r['cells'][e][t].get(f, np.nan)
                       for r in reps_by_k[k]]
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

    def lin(combo, rows):
        est = sum(co * F[f][rows].mean() for co, f in combo)
        boots = sum(co * boot[f][rows].mean(axis=0) for co, f in combo)
        return float(est), boots

    def ci(boots, level=0.95):
        a = (1 - level) / 2
        return [float(np.percentile(boots, 100 * a)),
                float(np.percentile(boots, 100 * (1 - a)))]

    def contrast(combo, rows, adj_m=1):
        est, boots = lin(combo, rows)
        p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        return {'delta': est, 'ci95': ci(boots),
                'ci_adj': ci(boots, 1 - 0.05 / adj_m),
                'p_diff': float(max(p, 1.0 / B))}

    allrows = list(range(len(keys)))
    res = {'design': {'reps_per_k': reps_n, 'base': BASE, 'B_boot': B,
                      'lambda0': LAMBDA0, 'a0': A0, 'alpha': ALPHA,
                      'cycles': CYCLES, 'determinism': bool(det_ok)}}
    table = {}
    for f in fields:
        est, _ = lin([(1.0, f)], allrows)
        table[f] = est
    res['table'] = table
    print('collapse', round(table['collapse'], 4),
          'S SEL FM/NM/V0M/base',
          [round(table[f'S_{a}_SEL'], 4) for a in ARMS],
          round(table['S_base_SEL'], 4), flush=True)
    for ph in ('W1', 'W2', 'R1', 'R2'):
        print(ph, 'SEL FM/NM/V0M/ABL',
              [round(table[f'{ph}_{a}_SEL'], 4) for a in ARMS],
              round(table[f'{ph}_ABL_SEL'], 4),
              'act', [round(table[f'{ph}_{a}_act'], 4) for a in ARMS],
              flush=True)
    # primarna obitelj: 4 W kontrasta
    prim = {}
    for ph in ('W1', 'W2'):
        prim[f'DR_N_{ph}'] = contrast(
            [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_NM_SEL')],
            allrows, adj_m=4)
        prim[f'DR_0_{ph}'] = contrast(
            [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_V0M_SEL')],
            allrows, adj_m=4)
    adj = C16.holm(np.array([prim[n]['p_diff'] for n in prim]))
    for (n, c), p in zip(prim.items(), adj):
        c['holm_p'] = float(p)
        print(f"W {n} {c['delta']:+.4f} "
              f"CI95[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] "
              f"CIadj[{c['ci_adj'][0]:+.4f},{c['ci_adj'][1]:+.4f}] "
              f"Holm={p:.4f}", flush=True)
    res['primary_W'] = prim
    min_lower = min(c['ci_adj'][0] for c in prim.values())
    w_pass = bool(min_lower > DELTA)
    # ablacija + diferencijalna
    abl = {}
    for ph in ('W1', 'W2', 'R1', 'R2'):
        for a in ARMS:
            abl[f'deltaM_{a}_{ph}'] = contrast(
                [(1.0, f'{ph}_{a}_SEL'), (-1.0, f'{ph}_ABL_SEL')],
                allrows)
        abl[f'diff_abl_FM-NM_{ph}'] = contrast(
            [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_NM_SEL')],
            allrows)
        # napomena: diferencijalna ablacija = (FM-ABL)-(NM-ABL)
        # = FM-NM identicno; biljezi se kao takva
    for n, c in abl.items():
        print(f"abl {n} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]", flush=True)
    res['ablation'] = abl
    # aktivacija
    act = {f'{ph}_{a}': table[f'{ph}_{a}_act']
           for ph in ('W1', 'W2', 'R1', 'R2') for a in ARMS}
    res['activation'] = act
    s3_fail = bool(min(act['W1_FM'], act['W2_FM']) < A0)
    # R kontrasti
    rcon = {}
    for ph in ('R1', 'R2'):
        rcon[f'DA_N_{ph}'] = contrast(
            [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_NM_SEL')],
            allrows, adj_m=4)
        rcon[f'DA_0_{ph}'] = contrast(
            [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_V0M_SEL')],
            allrows, adj_m=4)
        for n in (f'DA_N_{ph}', f'DA_0_{ph}'):
            c = rcon[n]
            print(f"R {n} {c['delta']:+.4f} "
                  f"CIadj[{c['ci_adj'][0]:+.4f},{c['ci_adj'][1]:+.4f}]",
                  flush=True)
    res['R_contrasts'] = rcon
    r_pass = bool(w_pass and
                  min(c['ci_adj'][0] for c in rcon.values()) > DELTA)
    # OLD guardrail
    guard = {}
    for k in (8, 16):
        for gname, truths in (('primary', PRIMARY), ('wall', WALL)):
            for ph in ('W1', 'W2'):
                rows = [i for i, x in enumerate(keys)
                        if x[0] == k and x[1] == 'OLD' and x[2] in truths]
                guard[f'k{k}_OLD_{gname}_{ph}'] = contrast(
                    [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_V0M_SEL')], rows)
    res['guardrail_OLD_FM-V0M'] = guard
    gviol = {n: c for n, c in guard.items() if c['delta'] < GUARD}
    gconf = {n: c for n, c in guard.items() if c['ci95'][1] < GUARD}
    for n, c in sorted(guard.items(), key=lambda x: x[1]['delta']):
        print(f"guard {n} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]", flush=True)
    # robustnost W kontrasta po env/k
    robust = {}
    for gname, rows in (
            ('OLD', [i for i, x in enumerate(keys) if x[1] == 'OLD']),
            ('NEW', [i for i, x in enumerate(keys) if x[1] == 'NEW']),
            ('k8', [i for i, x in enumerate(keys) if x[0] == 8]),
            ('k16', [i for i, x in enumerate(keys) if x[0] == 16])):
        for ph in ('W1', 'W2'):
            robust[f'{gname}_DR_N_{ph}'] = contrast(
                [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_NM_SEL')], rows)
            robust[f'{gname}_DR_0_{ph}'] = contrast(
                [(1.0, f'{ph}_FM_SEL'), (-1.0, f'{ph}_V0M_SEL')], rows)
    res['robustness_W'] = robust
    for n, c in robust.items():
        print(f"rob {n} {c['delta']:+.4f} "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]", flush=True)
    # STOP presuda
    if not det_ok:
        verdict = 'S1_INVALID_DETERMINISM'
    elif table['empty_keep'] > 0 or table['keep_mismatch'] > 0:
        verdict = 'S4_CONTROL_FAIL'
    elif s3_fail:
        verdict = 'S3_NEINFORMATIVAN_KANAL'
    elif w_pass and not gviol:
        verdict = 'W_PASS_RETENCIJA' + ('_R_PASS' if r_pass else
                                        '_R_FAIL')
    elif w_pass:
        verdict = 'W_PASS_ALI_S5_OLD_GUARDRAIL_FAIL'
    else:
        verdict = 'S6_W_FAIL_RETENCIJA_NIJE_POTVRDJENA'
    res['summary'] = {'W_pass': w_pass, 'min_adj_lower': min_lower,
                      'R_pass_confirmatory': r_pass,
                      'S3_fail': s3_fail,
                      'guardrail_violations': len(gviol),
                      'guardrail_confirmed': len(gconf)}
    res['verdict'] = verdict
    print('SUMMARY', res['summary'], flush=True)
    print('PRESUDA', verdict, flush=True)
    if not quick:
        json.dump(res, open(f'{HERE}/rezultati_fairy_ret_revc.json', 'w'),
                  indent=1)
    return res


if __name__ == '__main__':
    main()
