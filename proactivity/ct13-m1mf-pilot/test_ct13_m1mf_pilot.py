#!/usr/bin/env python3
"""
CT-13 M1/MF pilot preciznosti. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7. Kontekst AR163-AR167.
Pilot provjerava OSTVARIVOST granica MAE<=0.02,
max rezidual<=0.05, DeltaMAE(M1-MF)<=0.01; NE donosi
potvrdnu presudu razdvojivosti. Sve definicije zakljucane
u ovom docstringu PRIJE izvedbe; sve varijante prijavljene,
nijedna se ne bira po pilot EQ za potvrdni test.

DIZAJN: 200 rep/k pilot, k8 BEAM128/k16 BEAM512, svjezi
seedovi BASE=2026140000, AND2/XOR2/ANDOR4/ORAND4, OLD/NEW,
zamrznuti poolovi (generacija errA+0.008*size, CT-11 G1).
Faktorske celije P{OFF errA, CP errA+0.10*CP} x
Q{Q0: P-score eps=0.02 oko lidera; Q1: tie_frac0.05
P0REF, prag errA na poziciji ceil(0.05*pool) OFF rankinga,
svi errA<=prag ulaze} x S{S0: argmin(errA,size,seq) u Q,
P-neovisan (AR163); S1: proxy RA score-blind (CT-8)}.
G odgodjen, ENV izvan primarnog. Ishod: EQ celije =
sredina binarnog EQ preko repova unutar stratuma
(k x istina x okolina x P x Q x S); 128 celija.
Z i EQ agregiraju se sredinom preko repova.

Z (predselekcijski, po celiji, BEZ equiv/EQ/odabranog
kandidata; racuna se iz poola, P-scorea i Q clanstva prije
S odabira): log pool size; log|Q|; udio Q u poolu;
lider Q (min P-score, tie seq) errA/size/P-score;
errA kvantili u Q q10/q50/q90; srednji errA i size u Q;
udio Q izjednacen s liderovim errA; tie-mass granice
(udio Q na max errA u Q); logQ_P za eps {0.01,0.02,0.05}
(pool P-score kvorumi); gap lider-drugi razliciti P-score
u Q; sd P-score i sd errA u Q. Bez degeneriranih gap
kvantila. Sekundarna zakljucana varijanta M1pool: Z samo
iz poola (isti za svih 8 celija stratuma): log pool,
errA kvantili poola, udio izjednacenih s OFF liderom,
logQ_OFF eps {0.01,0.02,0.05}, OFF lider errA/size,
tie-mass frac0.05 praga.

MODELI (pravicnost): M1 EQ=f(Z); MF EQ=f(Z,P,Q,S,
P:Q,P:S,Q:S,P:Q:S dummies); MFfakt EQ=f(P,Q,S,interakcije)
sekundarno. Ista klasa modela i kapacitetno pravilo za
M1 i MF: (a) linearni ridge lambda=1.0; (b) RBF kernel
ridge lambda=1.0, gamma=1/d. Standardizacija SAMO train.
Bez tuninga, bez biranja klase po rezultatu: obje klase
prijavljene. Istina/okolina/k NISU znacajke.

OOS PODJELE (jednake za M1/MF, bez curenja preko
ponavljanja jer je jedinica agregirana celija stratuma):
primarno leave-one-truth-out (4 folda, held-out cijela
istina); sekundarno leave-one-env-out (2 folda) i
leave-one-(truth x env)-out (8 foldova).
MJERE: OOS MAE, max |rezidual|, DeltaMAE=M1-MF po klasi
modela i podjeli; reziduali po P/Q/S; osjetljivost na
podjelu (raspon fold MAE). Intervali: bootstrap B=500
preko repova (isti rep indeks preko stratuma istog k,
upareno), ponovna agregacija celija i refit ridge modela
(kernel ridge bez bootstrapa, samo tocka); percentilni
95% CI za MAE/max/DeltaMAE primarne podjele.
PRECIZNOST: sum celijske sredine pri 200 rep (SE iz
binarne varijance repova) i procjena pri 500 rep
(varijanca skalirana 200/500; projekcija MAE =
sqrt(max(MAE200^2-var200,0)+var500), PROCJENA oznacena);
split-half (100 rep) empirijska MAE za usporedbu.
OSTVARIVOST (pilot presuda): granica ostvariva ako je
tockasti OOS MAE<=0.02 i max<=0.05 i DeltaMAE<=0.01
primarne podjele za barem jednu zakljucanu klasu, uz CI;
ako sum poda sam prelazi granicu, preciznost nedovoljna
bez obzira na model. Pilot ne presudjuje razdvojivost.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct13-pilot')
import test_a5_ct13_pilot as CT13
CT13.BASE = 2026140000
BASE = CT13.BASE; REPS = 200
TRUTHS = CT13.TRUTHS; ENVS = CT13.ENVS
CT10, CT11, CT8, PILOT = CT13.CT10, CT13.CT11, CT13.CT8, CT13.PILOT
HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = [(p, q, s) for p in ('OFF', 'CP') for q in ('Q0', 'Q1')
         for s in ('S0', 'S1')]
ZNAMES = ['logpool', 'logQ', 'Qfrac', 'lead_errA', 'lead_size',
          'lead_score', 'errA_q10_Q', 'errA_q50_Q', 'errA_q90_Q',
          'errA_mean_Q', 'size_mean_Q', 'share_tied_lead_errA',
          'tie_mass_boundary', 'logQeps01', 'logQeps02', 'logQeps05',
          'gap_lead_second', 'sd_score_Q', 'sd_errA_Q']
ZPOOL = ['logpool', 'errA_q10_pool', 'errA_q50_pool', 'errA_q90_pool',
         'share_tied_offlead', 'logQoff01', 'logQoff02', 'logQoff05',
         'offlead_errA', 'offlead_size', 'tie_mass_frac05']


def z_cell(errA, size, seq, score, qidx, n):
    q = qidx
    lead = int(q[np.lexsort((seq[q], score[q]))[0]])
    pool_lead = int(np.lexsort((seq, score))[0])
    logq = [math.log(max(1, int(np.sum(score <= score[pool_lead] + e))))
            for e in (0.01, 0.02, 0.05)]
    uniq = np.unique(score[q])
    gap = float(uniq[1] - uniq[0]) if len(uniq) > 1 else 0.0
    return [math.log(n), math.log(len(q)), len(q) / n,
            float(errA[lead]), float(size[lead]), float(score[lead]),
            float(np.quantile(errA[q], .10)),
            float(np.quantile(errA[q], .50)),
            float(np.quantile(errA[q], .90)),
            float(errA[q].mean()), float(size[q].mean()),
            float(np.mean(errA[q] == errA[lead])),
            float(np.mean(errA[q] == errA[q].max())),
            logq[0], logq[1], logq[2], gap,
            float(np.std(score[q])), float(np.std(errA[q]))]


def z_pool(errA, size, seq, n):
    lead = int(np.lexsort((seq, errA))[0])
    m0 = max(1, int(math.ceil(0.05 * n)))
    order = np.lexsort((seq, errA))
    thresh = errA[order[m0 - 1]]
    logq = [math.log(max(1, int(np.sum(errA <= errA[lead] + e))))
            for e in (0.01, 0.02, 0.05)]
    return [math.log(n), float(np.quantile(errA, .10)),
            float(np.quantile(errA, .50)),
            float(np.quantile(errA, .90)),
            float(np.mean(errA == errA[lead])),
            logq[0], logq[1], logq[2],
            float(errA[lead]), float(size[lead]),
            float(np.mean(errA == thresh))]


def run_cell(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    cand, gen = CT13.build_candidates_beam(k, d, envB, truth, acorr,
                                           CT13.BEAMS[k])
    arr = PILOT.cand_arrays(cand)
    errA, cp, size = arr['errA'], arr['cp'], arr['size']
    equiv = arr['equiv'] > 0.5
    seq = np.array([c['seq'] for c in cand])
    uses_spur = np.array([c['uses_spur'] for c in cand], float)
    pool = CT8.BitPool(cand, nc + k)
    pred_w = pool.pred_words(Xtr)
    scores = {'OFF': errA.copy(), 'CP': errA + 0.10 * cp}
    n = len(cand)
    order_off = np.lexsort((seq, errA))
    m0 = max(1, int(math.ceil(0.05 * n)))
    thresh = errA[order_off[m0 - 1]]
    q1 = np.where(errA <= thresh)[0]
    zp = z_pool(errA, size, seq, n)
    out = {}
    for P in ('OFF', 'CP'):
        sc = scores[P]
        leader = int(np.lexsort((seq, sc))[0])
        q0 = np.where(sc <= sc[leader] + 0.02)[0]
        for Q, qidx in (('Q0', q0), ('Q1', q1)):
            z = z_cell(errA, size, seq, sc, qidx, n)
            # S0 argmin(errA,size,seq)
            jj0 = int(qidx[np.lexsort((seq[qidx], size[qidx],
                                       errA[qidx]))[0]])
            # S1 proxy RA (score-blind), CT13.select s score=errA
            r1 = CT13.select(qidx, errA, size, seq, equiv, uses_spur,
                             'S1', pred_w, ytr, size.min(), size.max())
            out[f'{P}_{Q}_S0'] = {'eq': float(equiv[jj0]), 'z': z,
                                  'zpool': zp, 'Qsize': int(len(qidx)),
                                  'Qfrac': float(len(qidx) / n)}
            out[f'{P}_{Q}_S1'] = {'eq': float(r1['equiv']), 'z': z,
                                  'zpool': zp, 'Qsize': int(len(qidx)),
                                  'Qfrac': float(len(qidx) / n)}
    return out


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    return {'k': k, 'rep': rep,
            'cells': {e: {t: run_cell(k, rep, t, e,
                                       draws[CT10.TRUTHS[t][0]])
                          for t in TRUTHS} for e in ENVS}}


def aggregate(reps_by_k, rep_idx=None):
    """Vraca listu celija: dict k,truth,env,P,Q,S,eq,z,zpool,eq_var_rep."""
    cells = []
    for k in (8, 16):
        reps = reps_by_k[k]
        idx = rep_idx[k] if rep_idx is not None else range(len(reps))
        reps = [reps[i] for i in idx]
        for e in ENVS:
            for t in TRUTHS:
                for (P, Q, S) in CELLS:
                    key = f'{P}_{Q}_{S}'
                    eqs = np.array([r['cells'][e][t][key]['eq']
                                    for r in reps])
                    zs = np.array([r['cells'][e][t][key]['z']
                                   for r in reps])
                    zps = np.array([r['cells'][e][t][key]['zpool']
                                    for r in reps])
                    cells.append({'k': k, 'truth': t, 'env': e, 'P': P,
                                  'Q': Q, 'S': S, 'eq': float(eqs.mean()),
                                  'eq_var_rep': float(eqs.var(ddof=1)),
                                  'z': zs.mean(axis=0).tolist(),
                                  'zpool': zps.mean(axis=0).tolist(),
                                  'Qfrac': float(np.mean(
                                      [r['cells'][e][t][key]['Qfrac']
                                       for r in reps]))})
    return cells


def design(cells, kind):
    X = []
    for c in cells:
        p = 1.0 if c['P'] == 'CP' else 0.0
        q = 1.0 if c['Q'] == 'Q1' else 0.0
        s = 1.0 if c['S'] == 'S1' else 0.0
        fac = [p, q, s, p * q, p * s, q * s, p * q * s]
        if kind == 'M1':
            X.append(list(c['z']))
        elif kind == 'M1pool':
            X.append(list(c['zpool']))
        elif kind == 'MF':
            X.append(list(c['z']) + fac)
        elif kind == 'MFfakt':
            X.append(fac)
    return np.array(X, float)


def fit_predict(Xtr, ytr, Xte, model):
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    if model == 'ridge':
        A1 = np.hstack([A, np.ones((len(A), 1))])
        B1 = np.hstack([B, np.ones((len(B), 1))])
        pen = np.eye(A1.shape[1]); pen[-1, -1] = 0.0
        w = np.linalg.solve(A1.T @ A1 + 1.0 * pen, A1.T @ ytr)
        return B1 @ w
    else:  # RBF kernel ridge
        d = A.shape[1]
        def K(U, V):
            d2 = ((U[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)
            return np.exp(-d2 / d)
        alpha = np.linalg.solve(K(A, A) + 1.0 * np.eye(len(A)),
                                ytr - ytr.mean())
        return ytr.mean() + K(B, A) @ alpha


def folds(cells, scheme):
    if scheme == 'truth':
        keys = TRUTHS; get = lambda c: c['truth']
    elif scheme == 'env':
        keys = ENVS; get = lambda c: c['env']
    else:
        keys = [(t, e) for t in TRUTHS for e in ENVS]
        get = lambda c: (c['truth'], c['env'])
    out = []
    for key in keys:
        te = [i for i, c in enumerate(cells) if get(c) == key]
        tr = [i for i in range(len(cells)) if i not in set(te)]
        out.append((str(key), tr, te))
    return out


def evaluate(cells, scheme='truth'):
    y = np.array([c['eq'] for c in cells])
    res = {}
    for kind in ('M1', 'M1pool', 'MF', 'MFfakt'):
        X = design(cells, kind)
        for model in ('ridge', 'kernel'):
            pred = np.full(len(cells), np.nan)
            fold_mae = {}
            for name, tr, te in folds(cells, scheme):
                pred[te] = fit_predict(X[tr], y[tr], X[te], model)
                fold_mae[name] = float(np.mean(np.abs(pred[te] - y[te])))
            resid = pred - y
            res[f'{kind}_{model}'] = {
                'mae': float(np.mean(np.abs(resid))),
                'max_resid': float(np.max(np.abs(resid))),
                'rmse': float(np.sqrt(np.mean(resid ** 2))),
                'fold_mae': fold_mae,
                'fold_mae_range': [float(min(fold_mae.values())),
                                   float(max(fold_mae.values()))],
                'resid_by_P': {p: float(np.mean(np.abs(
                    resid[[i for i, c in enumerate(cells)
                           if c['P'] == p]]))) for p in ('OFF', 'CP')},
                'resid_by_Q': {q: float(np.mean(np.abs(
                    resid[[i for i, c in enumerate(cells)
                           if c['Q'] == q]]))) for q in ('Q0', 'Q1')},
                'resid_by_S': {s: float(np.mean(np.abs(
                    resid[[i for i, c in enumerate(cells)
                           if c['S'] == s]]))) for s in ('S0', 'S1')},
                '_pred': pred.tolist()}
    for model in ('ridge', 'kernel'):
        res[f'deltaMAE_M1_MF_{model}'] = (
            res[f'M1_{model}']['mae'] - res[f'MF_{model}']['mae'])
    return res


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    print('CT-13 M1/MF pilot preciznosti, stvarno, prijedlog nije '
          'kanon' + (' [QUICK]' if quick else ''), flush=True)
    reps_by_k = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'; reps = []
        if os.path.exists(cache) and not quick:
            reps = json.load(open(cache)); print(f'k={k} cache {len(reps)}', flush=True)
        done = {r['rep'] for r in reps}
        todo = [r for r in range(reps_n) if r not in done]
        if todo:
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                step = 2 if quick else 10
                for s in range(0, len(todo), step):
                    reps.extend(p.map(run_rep, [(k, r) for r in todo[s:s+step]]))
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps_by_k[k] = [r for r in reps if r['rep'] < reps_n]
    cells = aggregate(reps_by_k)
    print(f'celija {len(cells)} EQ raspon '
          f"{min(c['eq'] for c in cells):.3f}-{max(c['eq'] for c in cells):.3f}",
          flush=True)
    results = {'design': {'reps_per_k': reps_n, 'base': BASE,
                          'znames': ZNAMES, 'zpool': ZPOOL,
                          'cells': [f'{p}_{q}_{s}' for p, q, s in CELLS]},
               'eq_cells': [{kk: c[kk] for kk in
                             ('k', 'truth', 'env', 'P', 'Q', 'S', 'eq',
                              'Qfrac')} for c in cells]}
    for scheme in ('truth', 'env', 'truth_env'):
        ev = evaluate(cells, scheme)
        for v in ev.values():
            if isinstance(v, dict):
                v.pop('_pred', None)
        results[scheme] = ev
        for name in ('M1_ridge', 'MF_ridge', 'M1_kernel', 'MF_kernel',
                     'M1pool_ridge', 'MFfakt_ridge'):
            r = ev[name]
            print(f"{scheme} {name} MAE={r['mae']:.4f} "
                  f"max={r['max_resid']:.4f} folds="
                  f"{r['fold_mae_range'][0]:.3f}-{r['fold_mae_range'][1]:.3f}",
                  flush=True)
        print(f"{scheme} deltaMAE ridge={ev['deltaMAE_M1_MF_ridge']:+.4f} "
              f"kernel={ev['deltaMAE_M1_MF_kernel']:+.4f}", flush=True)
    # sum poda celijske sredine
    var200 = float(np.mean([c['eq_var_rep'] for c in cells]) / reps_n)
    var500 = var200 * reps_n / 500.0
    results['noise_floor'] = {
        'mean_cell_var_rep': float(np.mean([c['eq_var_rep']
                                            for c in cells])),
        'se_cell_mean_200': math.sqrt(var200),
        'expected_abs_noise_200': math.sqrt(2 / math.pi * var200),
        'se_cell_mean_500_est': math.sqrt(var500),
        'expected_abs_noise_500_est': math.sqrt(2 / math.pi * var500)}
    for model in ('ridge', 'kernel'):
        mae = results['truth'][f'M1_{model}']['mae']
        results['noise_floor'][f'M1_{model}_mae500_proj_est'] = float(
            math.sqrt(max(mae ** 2 - var200, 0.0) + var500))
        mae_f = results['truth'][f'MF_{model}']['mae']
        results['noise_floor'][f'MF_{model}_mae500_proj_est'] = float(
            math.sqrt(max(mae_f ** 2 - var200, 0.0) + var500))
    print('noise', json.dumps(results['noise_floor']), flush=True)
    if not quick:
        # split-half 100 rep
        half = {k: list(range(100)) for k in (8, 16)}
        ev_half = evaluate(aggregate(reps_by_k, half), 'truth')
        results['split_half_100'] = {
            n: {kk: ev_half[n][kk] for kk in ('mae', 'max_resid')}
            for n in ('M1_ridge', 'MF_ridge', 'M1_kernel', 'MF_kernel')}
        results['split_half_100']['deltaMAE_ridge'] = \
            ev_half['deltaMAE_M1_MF_ridge']
        print('split100', json.dumps(results['split_half_100']), flush=True)
        # bootstrap preko repova, ridge, primarna podjela
        rng = np.random.default_rng(BASE + 900000)
        B = 500
        boot = {n: [] for n in ('M1_ridge', 'MF_ridge', 'M1_kernel',
                                'MF_kernel')}
        boot_delta = {'ridge': [], 'kernel': []}
        for b in range(B):
            idx = {k: rng.integers(0, reps_n, size=reps_n).tolist()
                   for k in (8, 16)}
            ev = evaluate(aggregate(reps_by_k, idx), 'truth')
            for n in boot:
                boot[n].append((ev[n]['mae'], ev[n]['max_resid']))
            for model in boot_delta:
                boot_delta[model].append(ev[f'deltaMAE_M1_MF_{model}'])
        ci = {}
        for n, vals in boot.items():
            maes = [v[0] for v in vals]; maxs = [v[1] for v in vals]
            ci[n] = {'mae_ci': [float(np.percentile(maes, 2.5)),
                                float(np.percentile(maes, 97.5))],
                     'max_ci': [float(np.percentile(maxs, 2.5)),
                                float(np.percentile(maxs, 97.5))],
                     'p_mae_le_002': float(np.mean([m <= 0.02
                                                    for m in maes])),
                     'p_max_le_005': float(np.mean([m <= 0.05
                                                    for m in maxs]))}
        for model, vals in boot_delta.items():
            ci[f'deltaMAE_{model}'] = {
                'ci': [float(np.percentile(vals, 2.5)),
                       float(np.percentile(vals, 97.5))],
                'p_le_001': float(np.mean([v <= 0.01 for v in vals]))}
        results['bootstrap_truth'] = ci
        print('boot', json.dumps(ci), flush=True)
        json.dump(CT8.sanitize(results),
                  open(f'{HERE}/rezultati_ct13_m1mf_pilot.json', 'w'),
                  indent=1)


if __name__ == '__main__':
    main()
