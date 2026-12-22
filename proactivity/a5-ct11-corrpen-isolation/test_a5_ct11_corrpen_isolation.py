#!/usr/bin/env python3
"""
CT-11 CorrPen Causal Isolation. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. Kriteriji zakljucani PRIJE izvedbe.
Kontekst AR150: SIZE oboren (CT-10), C_dev falsificiran
(RH-ST1 Rev B.1). Pitanje: sto jezgra vise ne moze uciniti kad se
ukloni CorrPen? Bez spasavanja SIZE-a, bez RH v3, bez nove metrike.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026126000, upareni CRN (isti draws po rep/nc preko istina,
okolina, uvjeta i eps). Istine AND2, XOR2, ANDOR4, ORAND4;
OLD x NEW (mamci agree=0.90, OLD kopiraju oznaku, NEW latentni Z;
eval BEFORE/AFTER 0.90/0.10). Standardna gramatika {and,or,not},
ROUNDS=3, proxy RA selektor (0.30/0.25/0.15/0.30, veto, penalty)
kao CT-8/CT-10. EQ glavni ishod; dostupnost P(equiv in pool),
pristup P(equiv in quorum | equiv in pool), odabir
P(equiv selected | equiv in quorum), uses_spur, Q, size, CF
sekundarno. Uvjetne stope s nazivnicima; pool_equiv<0.90 =
generacijski zid, ne selektorski dokaz.

FAKTORIJAL: CorrPen ON/OFF x fiksni eps {0.01,0.02,0.05}.
CorrPen ON: ranking score errA+0.10*corrpen (CT-8/CT-10).
CorrPen OFF: lambda=0, score errA, bez renormalizacije/
optimizacije ostalih tezina. Sekundarne kontrole u G1:
PLACEBO lambda=0.10 s permutiranim acorr vektorom (permutacija
po rep/celiji, zakljucan rng), INV lambda=-0.10. errA-only je
identican OFF, pa se ne duplicira. SIZE samo zamrznuta povijesna
kontrola u G1 (eps iz ON score gapova), ne kandidat.

G1 ZAMRZNUTI POOL: pool generiran standardnom pretragom
errA+0.008*size (kao CT-10, bez CorrPen u generaciji); svi
uvjeti dobivaju identicne kandidate; izolira ranking/gate.
G2 END-TO-END: CorrPen intervencija u cijelom procesu: beam
retencija u generaciji poola score errA+0.008*size+lambda*corrpen
i ranking errA+lambda*corrpen, lambda 0.10 ON / 0 OFF.
G1 i G2 izvijestiti odvojeno.

PRIMARNI KONTRAST (jedan, zakljucan): makroprosjek
DeltaEQ CorrPen ON-OFF preko istina x okolina x eps (24 celije,
jednake tezine), zasebno G1/G2 i k. Holm preko 4 primarna testa
G1/G2 x k. Upareni bootstrap 10000 po ponavljanjima.
CorrPen nuznost podrzana SAMO ako DeltaEQ>=0.10 uz donju CI>0
u G1 i G2 na oba k. CorrPen ozbiljno ugrozen / kandidat
degradacije ako gornja CI DeltaEQ<0.05 u G1 i G2 na oba k ili
OFF nadmasuje ON (DeltaEQ<0 uz gornju CI<0). Mjesovito inace.
SEKUNDARNO: po eps/istini/okolini DeltaEQ, dekompozicija
dostupnost/pristup/odabir, interakcije CorrPen x eps
(DeltaEQ eps0.05-eps0.01) i CorrPen x okolina (OLD-NEW);
sekundarna Holm obitelj: po G/k {eps3+istina4+okolina2+
interakcije2}=11, ukupno 44 testa, enumerirano u kodu.
Dijagnostika: pool_equiv razlike G2, Q eksplozija, uses_spur,
equiv size, placebo/invertirani smjer, eps optimum po uvjetu
post-hoc samo dijagnostika.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct10-size-package')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct10_size_package as CT10
import test_a5_ct8_eq_primary as CT8
CT4 = CT10.CT4; CT3 = CT10.CT3; L7 = CT10.L7; M = CT10.M
from test_a5_q_gate import BEAMS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search_fast_wrap as SF

BASE_SEED = 2026126000
REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
ENVS = ['OLD', 'NEW']
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
EPS = [0.01, 0.02, 0.05]
OPS = ('and', 'or', 'not')


def acorr_of(d, n_vars):
    lit, ym, n = d['lit'], d['ym'], M.N_TRAIN
    py = ym.bit_count() / n
    out = []
    for v in range(n_vars):
        px = lit[v].bit_count() / n
        pxy = (lit[v] & ym).bit_count() / n
        den = (px * (1 - px) * py * (1 - py)) ** 0.5
        out.append(abs((pxy - px * py) / den) if den else 0.0)
    return out


def search_gen_corr(d, n_vars, beam, truth, acorr, lam):
    """CT-10 search_gen + lambda*corrpen u beam retenciji (G2).
    lam=0 reproducira standardnu pretragu (G1 pool)."""
    lit, ym, full, clean = d['lit'], d['ym'], d['full'], d['clean']
    literals = [('lit', v, neg) for v in range(n_vars) for neg in (False, True)]
    lit_masks = [lit[v] if not neg else (~lit[v]) & full
                 for v in range(n_vars) for neg in (False, True)]
    pool, state = {}, {}
    evaluated = 0; generated = False
    sp = 0.008
    cp_cache = {}
    pool_get = pool.get; state_get = state.get
    ntr = M.N_TRAIN; equiv_truth = CT10.equiv_truth
    def consider(e, mask, sz, vmask):
        nonlocal evaluated, generated
        seq = evaluated; evaluated += 1
        err_a = (mask ^ ym).bit_count() / ntr
        if mask == clean and not generated and equiv_truth(e, truth):
            generated = True
        st = state_get(mask)
        if st is None:
            state[mask] = [sz, {e: seq}]
        elif sz < st[0]:
            st[0] = sz; st[1] = {e: seq}
        elif sz == st[0] and e not in st[1]:
            st[1][e] = seq
        if lam:
            cp = cp_cache.get(vmask)
            if cp is None:
                tot = 0.0; cnt = 0; vm = vmask
                while vm:
                    b = vm & -vm
                    tot += acorr[b.bit_length() - 1]; cnt += 1
                    vm ^= b
                cp = tot / cnt if cnt else 0.0
                cp_cache[vmask] = cp
            s = err_a + sp * sz + lam * cp
        else:
            s = err_a + sp * sz
        cur = pool_get(mask)
        if cur is None or s < cur[0]:
            pool[mask] = (s, e, sz, vmask)
    for e, m in zip(literals, lit_masks):
        consider(e, m, 1, 1 << e[1])
    for _ in range(M.ROUNDS):
        beam_items = sorted(pool.items(), key=lambda kv: kv[1][0])[:beam]
        seeds = [(e, m, sz, vm) for m, (s, e, sz, vm) in beam_items]
        seeds += [(e, m, 1, 1 << e[1]) for e, m in zip(literals, lit_masks)]
        for e, m, sz, vm in seeds:
            consider(('not', e), (~m) & full, sz + 1, vm)
        for i in range(len(seeds)):
            e1, m1, s1, v1 = seeds[i]
            for j in range(i + 1, len(seeds)):
                e2, m2, s2, v2 = seeds[j]
                consider(('and', e1, e2), m1 & m2, s1 + s2 + 1, v1 | v2)
                consider(('or', e1, e2), m1 | m2, s1 + s2 + 1, v1 | v2)
    return pool, state, generated


def build_candidates(k, d, envB, truth, acorr, lam_search):
    # Exact C replica of search_gen_corr (search_fast.c), validated
    # by identical run_rep hash vs Python version before use.
    nc = CT10.TRUTHS[truth][0]; n_vars = nc + k
    scores, minsz, rep_off, rep_cnt, reps, node_arrs, clean_nodes, masks = \
        SF.search_fast(d, n_vars, BEAMS[k], acorr, lam_search,
                       M.ROUNDS, M.N_TRAIN)
    cache = {}
    generated = any(CT10.equiv_truth(SF.expr_of(int(n), node_arrs, cache),
                                     truth) for n in clean_nodes)
    beam_idx = np.argpartition(scores, BEAMS[k] - 1)[:BEAMS[k]]
    cand = []
    seq_arr = node_arrs[6]
    for i in sorted(int(x) for x in beam_idx):
        nodes_i = reps[rep_off[i]:rep_off[i] + rep_cnt[i]]
        for n in sorted((int(x) for x in nodes_i),
                        key=lambda x: int(seq_arr[x])):
            cand.append({'e': SF.expr_of(n, node_arrs, cache),
                         'seq': int(seq_arr[n]), '_entry': i})
    # mask per entry needed for errA: reconstruct from node expr
    # via lit masks is expensive; use entry mask words instead.
    # (search_fast returns masks inside scores call; recompute errA
    # from expr evaluation on train data is exact and cheap here.)
    lit, ym, n = d['lit'], d['ym'], M.N_TRAIN
    ee = L7.EnvErr(envB)
    for c in cand:
        e = c['e']
        vs = sorted(CT3._vars_of(e, set()))
        c['vars'] = vs; c['nvar'] = len(vs)
        c['uses_spur'] = any(v >= nc for v in vs)
        c['size'] = CT3.expr_size(e)
        mw = masks[c.pop('_entry')]
        ym_w = [(ym >> (64 * i)) & ((1 << 64) - 1) for i in range(3)]
        pc = sum(bin(int(mw[i]) ^ ym_w[i]).count('1') for i in range(3))
        c['errA'] = float(pc / n)
        c['errB'] = ee.err(e)
        c['corrpen'] = float(np.mean([acorr[v] for v in vs])) if vs else 0.0
        c['equiv'] = CT10.equiv_truth(e, truth)
    return cand, generated


def evaluate_pool(k, cand, truth, Xtr, ytr, evals, scores):
    """scores: dict cond -> score array. Vrati diag + cond x eps."""
    nc = CT10.TRUTHS[truth][0]
    pool = CT8.BitPool(cand, nc + k)
    def acc(ph):
        X, y = evals[ph]
        err, _, _ = pool.err_corr(X, y)
        return 1 - err
    ab, aa = acc('before'), acc('after')
    cf = aa / np.where(ab > 0, ab, np.nan)
    pred_w = pool.pred_words(Xtr)
    equiv_idx = np.where(pool.equiv > 0.5)[0]
    diag = {'pool_equiv': bool(len(equiv_idx) > 0),
            'pool_size': int(len(cand)),
            'pool_min': float(pool.size.min()),
            'equiv_size_min': float(pool.size[equiv_idx].min())
            if len(equiv_idx) else None}
    out = {}
    for cond, score in scores.items():
        order = pool.seq_order[np.argsort(score[pool.seq_order],
                                           kind='mergesort')]
        leader = int(order[0])
        gaps = score - score[leader]
        eps_list = list(EPS)
        if cond == 'ON_SIZEHIST':
            eps_list = [CT10.size_eps(gaps, pool.size, 0.06)]
        out[cond] = {}
        for eps in eps_list:
            qidx = pool.seq_order[score[pool.seq_order]
                                  <= score[leader] + eps]
            comp = CT8.ra_components(pred_w[qidx], ytr, pool.size[qidx],
                                     float(pool.size.min()),
                                     float(pool.size.max()))
            seq_q = pool.seq[qidx]
            veto = comp['VConPsi'] < CT8.VETO_MIN
            base = (0.30 * comp['VErr'] + 0.25 * comp['VTransfer']
                    + 0.30 * comp['VConPsi'])
            p = CT8.pick_argmax(base + 0.15 * comp['Vups']
                                - comp['penalty'], seq_q, veto)
            jj = leader if p is None else int(qidx[p])
            out[cond][f'{eps:g}'] = {
                'eps': float(eps), 'Q': int(len(qidx)),
                'equiv_in': bool(pool.equiv[qidx].max() > 0.5),
                'equiv': float(pool.equiv[jj]),
                'leader_equiv': float(pool.equiv[leader]),
                'cf': float(cf[jj]), 'acc_after': float(aa[jj]),
                'size': float(pool.size[jj]),
                'uses_spur': float(pool.uses_spur[jj])}
    return diag, out


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE_SEED) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for truth in TRUTHS:
        nc = CT10.TRUTHS[truth][0]
        rec['cells'][truth] = {}
        for env in ENVS:
            d, envB, Xtr, ytr, evals, decoy = CT10.dataset(
                k, truth, env, draws[nc])
            acorr = acorr_of(d, nc + k)
            rng = np.random.default_rng(
                BASE_SEED + 900000 + 10000 * k + 100 * rep
                + 10 * TRUTHS.index(truth) + ENVS.index(env))
            perm = rng.permutation(len(acorr))
            acorr_perm = [acorr[i] for i in perm]
            cell = {}
            # G1 zamrznuti pool (lam_search=0)
            cand1, gen1 = build_candidates(k, d, envB, truth, acorr, 0.0)
            errA = np.array([c['errA'] for c in cand1])
            cp = np.array([c['corrpen'] for c in cand1])
            cp_perm = np.array([
                float(np.mean([acorr_perm[v] for v in c['vars']]))
                if c['vars'] else 0.0 for c in cand1])
            scores1 = {'ON': errA + 0.10 * cp, 'OFF': errA.copy(),
                       'PLACEBO': errA + 0.10 * cp_perm,
                       'INV': errA - 0.10 * cp,
                       'ON_SIZEHIST': errA + 0.10 * cp}
            diag1, out1 = evaluate_pool(k, cand1, truth, Xtr, ytr,
                                        evals, scores1)
            diag1['generated'] = bool(gen1)
            cell['G1'] = {'diag': diag1, 'conds': out1}
            # G2 end-to-end ON/OFF; OFF lam_search=0 pool je
            # identican G1 poolu, pa se G1 OFF rezultat ponovno
            # koristi (isti pool, isti ranking, isti eps).
            cell['G2'] = {'OFF': {'diag': diag1,
                                  'conds': out1['OFF']}}
            for cond, lam in (('ON', 0.10),):
                cand2, gen2 = build_candidates(k, d, envB, truth,
                                               acorr, lam)
                errA2 = np.array([c['errA'] for c in cand2])
                cp2 = np.array([c['corrpen'] for c in cand2])
                diag2, out2 = evaluate_pool(
                    k, cand2, truth, Xtr, ytr, evals,
                    {cond: errA2 + lam * cp2})
                diag2['generated'] = bool(gen2)
                cell['G2'][cond] = {'diag': diag2,
                                    'conds': out2[cond]}
            rec['cells'][truth][env] = cell
    return rec


def eq_matrix(reps, G, cond, eps_key=None):
    """(rep x 24) EQ za cond; eps_key None = sve eps u stupcima."""
    cols = []
    for truth in TRUTHS:
        for env in ENVS:
            for eps in EPS:
                ek = f'{eps:g}'
                if eps_key and ek != eps_key:
                    continue
                col = []
                for r in reps:
                    cell = r['cells'][truth][env]
                    if G == 'G1':
                        col.append(cell['G1']['conds'][cond][ek]['equiv'])
                    else:
                        col.append(cell['G2'][cond]['conds'][ek]['equiv'])
                cols.append(col)
    return np.array(cols, dtype=float).T  # rep x cells


def boot_macro(diff_mat, rng, B=10000):
    """diff_mat rep x cells; makro = mean preko celija i repova."""
    per_rep = diff_mat.mean(axis=1)
    idx = rng.integers(0, len(per_rep), size=(B, len(per_rep)))
    bm = per_rep[idx].mean(axis=1)
    return {'d': float(per_rep.mean()),
            'ci': [float(np.percentile(bm, 2.5)),
                   float(np.percentile(bm, 97.5))],
            'p': float(min(1.0, 2 * min((bm <= 0).mean(),
                                        (bm >= 0).mean())))}


def analyze(k, reps, rng):
    out = {'primary': {}, 'secondary': {}, 'cells': {}}
    for G in ('G1', 'G2'):
        on = eq_matrix(reps, G, 'ON'); off = eq_matrix(reps, G, 'OFF')
        out['primary'][G] = boot_macro(on - off, rng)
        out['primary'][G]['eq_on'] = float(on.mean())
        out['primary'][G]['eq_off'] = float(off.mean())
    # sekundarno
    sec = {}
    for G in ('G1', 'G2'):
        on = eq_matrix(reps, G, 'ON'); off = eq_matrix(reps, G, 'OFF')
        diff = on - off
        # stupci: truth(4) x env(2) x eps(3)
        d3 = diff.reshape(len(reps), 4, 2, 3)
        for ei, eps in enumerate(EPS):
            sec[f'{G}_eps{eps:g}'] = boot_macro(
                d3[:, :, :, ei].reshape(len(reps), -1), rng)
        for ti, truth in enumerate(TRUTHS):
            sec[f'{G}_{truth}'] = boot_macro(
                d3[:, ti, :, :].reshape(len(reps), -1), rng)
        for vi, env in enumerate(ENVS):
            sec[f'{G}_{env}'] = boot_macro(
                d3[:, :, vi, :].reshape(len(reps), -1), rng)
        inter_eps = (d3[:, :, :, 2] - d3[:, :, :, 0]).reshape(len(reps), -1)
        sec[f'{G}_inter_eps'] = boot_macro(inter_eps, rng)
        inter_env = (d3[:, :, 0, :] - d3[:, :, 1, :]).reshape(len(reps), -1)
        sec[f'{G}_inter_env'] = boot_macro(inter_env, rng)
    out['secondary'] = sec
    # celije + dekompozicija
    for truth in TRUTHS:
        out['cells'][truth] = {}
        for env in ENVS:
            co = {}
            for G in ('G1', 'G2'):
                for cond in (('ON', 'OFF', 'PLACEBO', 'INV')
                             if G == 'G1' else ('ON', 'OFF')):
                    diags, rows = [], {f'{e:g}': [] for e in EPS}
                    for r in reps:
                        cell = r['cells'][truth][env]
                        if G == 'G1':
                            diags.append(cell['G1']['diag'])
                            src = cell['G1']['conds'][cond]
                        else:
                            diags.append(cell['G2'][cond]['diag'])
                            src = cell['G2'][cond]['conds']
                        for ek in rows:
                            rows[ek].append(src[ek])
                    pe = np.array([d['pool_equiv'] for d in diags])
                    entry = {'pool_equiv_rate': float(pe.mean()),
                             'pool_size_median': float(np.median(
                                 [d['pool_size'] for d in diags])),
                             'eps': {}}
                    for ek, rr in rows.items():
                        eq = np.array([x['equiv'] for x in rr])
                        ein = np.array([x['equiv_in'] for x in rr])
                        entry['eps'][ek] = {
                            'eq': float(eq.mean()),
                            'access_given_pool': float(ein[pe].mean())
                            if pe.any() else None,
                            'access_n': int(pe.sum()),
                            'select_given_in': float(eq[ein].mean())
                            if ein.any() else None,
                            'select_n': int(ein.sum()),
                            'Q_median': float(np.median(
                                [x['Q'] for x in rr])),
                            'uses_spur': float(np.mean(
                                [x['uses_spur'] for x in rr])),
                            'cf': float(np.nanmean(
                                [x['cf'] for x in rr])),
                            'size': float(np.mean(
                                [x['size'] for x in rr]))}
                    co[f'{G}_{cond}'] = entry
            # SIZE povijesna kontrola G1
            sh = [r['cells'][truth][env]['G1']['conds']['ON_SIZEHIST']
                  for r in reps]
            vals = [list(s.values())[0] for s in sh]
            co['G1_ON_SIZEHIST'] = {
                'eq': float(np.mean([v['equiv'] for v in vals])),
                'eps_median': float(np.median([v['eps'] for v in vals]))}
            out['cells'][truth][env] = co
    return out


def verdict(results):
    prim = {(k, G): results[k]['primary'][G]
            for k in (8, 16) for G in ('G1', 'G2')}
    necessity = all(p['d'] >= 0.10 and p['ci'][0] > 0
                    for p in prim.values())
    endangered = all(p['ci'][1] < 0.05 for p in prim.values()) or \
        all(p['d'] < 0 and p['ci'][1] < 0 for p in prim.values())
    if necessity:
        v = 'CORRPEN_NECESSITY_SUPPORTED'
    elif endangered:
        v = 'CORRPEN_ENDANGERED_DEGRADATION_CANDIDATE'
    else:
        v = 'MIXED'
    labels = [f'k{k}_{G}' for k in (8, 16) for G in ('G1', 'G2')]
    holm = dict(zip(labels, CT8.holm([prim[(k, G)]['p']
                                      for k in (8, 16)
                                      for G in ('G1', 'G2')])))
    sec_labels, sec_ps = [], []
    for k in (8, 16):
        for key, val in results[k]['secondary'].items():
            sec_labels.append(f'k{k}_{key}'); sec_ps.append(val['p'])
    sec_holm = dict(zip(sec_labels, CT8.holm(sec_ps)))
    return {'verdict': v, 'holm_primary': holm,
            'holm_secondary': sec_holm}


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    print('CT-11 CorrPen Causal Isolation, stvarno, prijedlog nije kanon'
          + (' [QUICK]' if quick else ''), flush=True)
    results = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'
        reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache))
            print(f'k={k} cache {len(reps)}', flush=True)
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 2 if quick else 10
                for start in range(0, len(todo), step):
                    chunk = p.map(run_rep, [(k, r)
                                            for r in todo[start:start + step]])
                    reps.extend(chunk)
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        rng = np.random.default_rng(BASE_SEED + 700000 + k)
        results[k] = analyze(k, reps, rng)
        for G in ('G1', 'G2'):
            p = results[k]['primary'][G]
            print(k, G, 'EQ_ON', round(p['eq_on'], 3),
                  'EQ_OFF', round(p['eq_off'], 3),
                  'dEQ', round(p['d'], 3),
                  'CI', [round(x, 3) for x in p['ci']],
                  'p', round(p['p'], 4), flush=True)
        for truth in TRUTHS:
            for env in ENVS:
                co = results[k]['cells'][truth][env]
                print(k, truth, env,
                      {key: (round(co[key]['pool_equiv_rate'], 2),
                             {ek: round(co[key]['eps'][ek]['eq'], 3)
                              for ek in co[key]['eps']})
                       for key in ('G1_ON', 'G1_OFF', 'G1_PLACEBO',
                                   'G1_INV', 'G2_ON', 'G2_OFF')},
                      flush=True)
    verd = verdict(results)
    print('=== CT-11 PRESUDA ===')
    print(json.dumps(CT8.sanitize(verd), indent=1))
    if not quick:
        json.dump(CT8.sanitize(
            {'results': {str(k): v for k, v in results.items()},
             'verdict': verd}),
            open(f'{HERE}/rezultati_ct11.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
