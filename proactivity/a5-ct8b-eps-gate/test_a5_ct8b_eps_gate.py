#!/usr/bin/env python3
"""
CT-8b eps-gate / CorrPen ranking brutal test. STVARNO IZVEDENO,
PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7. Dopunski rez nakon
CT-8 dizajna; ne mijenja CT-8/CT-7d kriterije retroaktivno.
Kriteriji zapisani PRIJE izvedbe ovog reza. Quick=provjera koda.

Radna hipoteza za srusiti: usko grlo je CorrPen ranking +
eps-gate, ne Vupsilon. Ne dokazivati Vups, ne spasavati RIDI,
ne potvrdjivati jezgru.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
base 2026121900 (razliciti od CT-7d i CT-8), upareni CRN.
AND2 primarno, XOR2 sekundarno; OLD x NEW kao CT-8.
Eps grid {0,0.005,0.01,0.015,0.02,0.025,0.03,0.04,0.05,
0.075,0.10,0.15} + INF (bez eps vrata, cijeli pool).
Score=errA+0.10*corrpen, lider argmin tie seq, kvorum
score<=lider+eps. Arms po eps: OFF(lider), VU_ONLY(min-size
u kvorumu), RA_NOVU, RA_FULL (proxy RA kao CT-7/8).
Mjere: pool_equiv, equiv_in_quorum, Q, score-gap najboljeg
ekvivalentnog prema lideru (min score equiv - lider score;
inf ako nema equiv u poolu), rang najboljeg equiv u score
poretku, near-equiv gustoca (acc_AFTER>=0.95 i nije equiv)
u poolu/kvorumu, EQ/CF/acc_AFTER/size/uses_spur po arm/eps,
EQ uvjetno na equiv_in_quorum, oracle-in-pool EQ=pool_equiv.

KRITERIJI PRIJE IZVEDBE:
 E1 eps-gate usko grlo (AND2 NEW, po k): pool_equiv>=0.95 i
   equiv_in_quorum(eps0.02)<0.80 i RA_FULL EQ raste
   eps0.02->0.10 za >=0.10 uz donju 95% CI>0 i EQ|in-quorum
   pri eps0.10 >=0.80. Prolaz po k zasebno; oba k = jak prolaz.
 E2 siri eps pusta mamce (AND2 OLD): RA_FULL uses_spur raste
   eps0.02->0.10 za >=0.10 uz CI bez nule, ili EQ pada >=0.05.
 E3 ranking dekompozicija opisno: gap kvantili, equiv_in po
   eps, EQ|in vs EQ|out; identitet equiv_in = (gap<=eps)
   mora vrijediti.
 Primarna Holm obitelj 8: AND2 NEW RA EQ eps0.05-0.02 i
 eps0.10-0.02 (k8/k16=4), AND2 NEW equiv_in eps0.10-0.02
 (2), AND2 OLD RA uses_spur eps0.10-0.02 (2). XOR2 sekundarno
 Holm 8 analogno. Bootstrap upareni 10000.
 Skrivene varijable staticki: 5-fold CV logistic predikcija
 RA_FULL EQ(eps0.02) iz gap/Q/near-density/lider-score/
 pool-size vs samo gap; AUC razlika bootstrap po rep.
 Ograda: gap po konstrukciji odredjuje equiv_in, pa visok
 AUC gap-a nije otkrice nego provjera dekompozicije.
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct8-eq-primary')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct4-motif-decomposition')
import test_a5_ct8_eq_primary as CT8
import test_a5_ct4_motif_decomposition as CT4

CT8.BASE_SEED = 2026121900
REPS = 200
HERE = os.path.dirname(os.path.abspath(__file__))
EPS_GRID = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15]
ARMS = ['OFF', 'VU_ONLY', 'RA_NOVU', 'RA_FULL']


def ename(eps):
    return 'INF' if math.isinf(eps) else f'E{eps:g}'


def run_rep(args):
    k, rep = args
    dr = CT8.base_draws(k, rep)
    out = {'k': k, 'rep': rep, 'cells': {}}
    for truth in CT8.TRUTHS:
        out['cells'][truth] = {}
        for env in CT8.ENVS:
            d, envB, Xtr, ytr, evals, decoy_corr = CT8.dataset(k, truth, env, dr)
            cand, generated = CT4.build_candidates(k, d, envB, truth)
            pool = CT8.BitPool(cand, 2 + k)
            def acc(ph):
                X, y = evals[ph]
                err, _, _ = pool.err_corr(X, y)
                return 1 - err
            ab, aa = acc('before'), acc('after')
            cf = aa / np.where(ab > 0, ab, np.nan)
            score = pool.errA0 + 0.10 * pool.corrpen0
            order = pool.seq_order[np.argsort(score[pool.seq_order], kind='mergesort')]
            # rank in score order (tie seq via seq_order pre-sort + mergesort)
            rank = np.empty(len(cand), dtype=int)
            rank[order] = np.arange(len(cand))
            leader = int(order[0])
            equiv_idx = np.where(pool.equiv > 0.5)[0]
            if len(equiv_idx):
                best_eq = int(equiv_idx[np.lexsort((pool.seq[equiv_idx], score[equiv_idx]))[0]])
                gap = float(score[best_eq] - score[leader])
                best_rank = int(rank[best_eq])
            else:
                best_eq = -1; gap = float('inf'); best_rank = -1
            near = (aa >= 0.95) & (pool.equiv < 0.5)
            pred_w = pool.pred_words(Xtr)
            cell = {'generated': bool(generated),
                    'pool_equiv': bool(len(equiv_idx) > 0),
                    'pool_size': int(len(cand)),
                    'decoy_label_corr': float(decoy_corr),
                    'leader_score': float(score[leader]),
                    'gap_best_equiv': gap, 'best_equiv_rank': best_rank,
                    'near_density_pool': float(near.mean()),
                    'eps': {}}
            for eps in EPS_GRID + [float('inf')]:
                if math.isinf(eps):
                    qidx = pool.seq_order
                else:
                    qidx = pool.seq_order[score[pool.seq_order] <= score[leader] + eps]
                comp = CT8.ra_components(pred_w[qidx], ytr, pool.size[qidx],
                                         float(pool.size.min()), float(pool.size.max()))
                seq_q = pool.seq[qidx]
                veto = comp['VConPsi'] < CT8.VETO_MIN
                base = 0.30 * comp['VErr'] + 0.25 * comp['VTransfer'] + 0.30 * comp['VConPsi']
                picks = {'OFF': leader,
                         'VU_ONLY': int(qidx[CT8.pick_argmax(comp['Vups'], seq_q)])}
                for arm, w in (('RA_NOVU', 0.0), ('RA_FULL', 0.15)):
                    p = CT8.pick_argmax(base + w * comp['Vups'] - comp['penalty'], seq_q, veto)
                    picks[arm] = leader if p is None else int(qidx[p])
                eq_in = bool(pool.equiv[qidx].max() > 0.5) if len(qidx) else False
                ecell = {'Q': int(len(qidx)), 'equiv_in': eq_in,
                         'near_density_q': float(near[qidx].mean()) if len(qidx) else 0.0,
                         'veto_rate': float(veto.mean()), 'arms': {}}
                for arm, jj in picks.items():
                    ecell['arms'][arm] = {
                        'pick': int(jj), 'equiv': float(pool.equiv[jj]),
                        'cf': float(cf[jj]), 'acc_after': float(aa[jj]),
                        'size': float(pool.size[jj]),
                        'uses_spur': float(pool.uses_spur[jj])}
                cell['eps'][ename(eps)] = ecell
            out['cells'][truth][env] = cell
    return out


def boot_diff(a, b, rng, B=10000):
    return CT8.boot_diff(np.asarray(a, float), np.asarray(b, float), rng, B)


def analyze(k, reps, rng):
    out = {}
    for truth in CT8.TRUTHS:
        out[truth] = {}
        for env in CT8.ENVS:
            cells = [r['cells'][truth][env] for r in reps]
            gaps = np.array([c['gap_best_equiv'] for c in cells])
            co = {'generated_n': int(sum(c['generated'] for c in cells)),
                  'pool_equiv_rate': float(np.mean([c['pool_equiv'] for c in cells])),
                  'pool_size_mean': float(np.mean([c['pool_size'] for c in cells])),
                  'decoy_label_corr': float(np.mean([c['decoy_label_corr'] for c in cells])),
                  'gap_quantiles': {q: (float(np.quantile(gaps[np.isfinite(gaps)], float(q)))
                                        if np.isfinite(gaps).any() else None)
                                    for q in ('0.1', '0.25', '0.5', '0.75', '0.9')},
                  'gap_le_eps_identity_max_err': float(max(
                      abs(np.mean([c['eps'][ename(eps)]['equiv_in'] for c in cells])
                          - np.mean(gaps <= eps)) for eps in EPS_GRID)),
                  'near_density_pool': float(np.mean([c['near_density_pool'] for c in cells])),
                  'eps': {}, 'diffs': {}}
            for eps in EPS_GRID + [float('inf')]:
                en = ename(eps)
                eq_in = np.array([c['eps'][en]['equiv_in'] for c in cells], float)
                ecell = {'Q_median': float(np.median([c['eps'][en]['Q'] for c in cells])),
                         'Q_mean': float(np.mean([c['eps'][en]['Q'] for c in cells])),
                         'equiv_in_rate': float(eq_in.mean()),
                         'near_density_q': float(np.mean([c['eps'][en]['near_density_q'] for c in cells])),
                         'arms': {}}
                for arm in ARMS:
                    eq = np.array([c['eps'][en]['arms'][arm]['equiv'] for c in cells])
                    ecell['arms'][arm] = {
                        'equiv': float(eq.mean()), 'equiv_n': int(eq.sum()),
                        'eq_given_in': float(eq[eq_in > 0.5].mean()) if (eq_in > 0.5).any() else None,
                        'eq_given_out': float(eq[eq_in < 0.5].mean()) if (eq_in < 0.5).any() else None,
                        'cf': float(np.mean([c['eps'][en]['arms'][arm]['cf'] for c in cells])),
                        'acc_after': float(np.mean([c['eps'][en]['arms'][arm]['acc_after'] for c in cells])),
                        'size': float(np.mean([c['eps'][en]['arms'][arm]['size'] for c in cells])),
                        'uses_spur': float(np.mean([c['eps'][en]['arms'][arm]['uses_spur'] for c in cells]))}
                co['eps'][en] = ecell
            for eps in (0.05, 0.10, 0.15, float('inf')):
                en = ename(eps)
                for arm in ('RA_FULL', 'VU_ONLY', 'RA_NOVU'):
                    for field in ('equiv', 'cf', 'uses_spur', 'size'):
                        a = [c['eps'][en]['arms'][arm][field] for c in cells]
                        b = [c['eps']['E0.02']['arms'][arm][field] for c in cells]
                        co['diffs'][f'{arm}_{en}-E0.02_{field}'] = boot_diff(a, b, rng)
                a = [c['eps'][en]['equiv_in'] for c in cells]
                b = [c['eps']['E0.02']['equiv_in'] for c in cells]
                co['diffs'][f'equiv_in_{en}-E0.02'] = boot_diff(a, b, rng)
            # hidden-variable prediction RA_FULL EQ at eps0.02
            y = np.array([c['eps']['E0.02']['arms']['RA_FULL']['equiv'] for c in cells])
            feats = np.column_stack([
                np.where(np.isfinite(gaps), gaps, 1.0),
                [c['eps']['E0.02']['Q'] for c in cells],
                [c['near_density_pool'] for c in cells],
                [c['leader_score'] for c in cells],
                [c['pool_size'] for c in cells]])
            def cv_auc(F):
                pred = np.full(len(y), np.nan)
                folds = np.arange(len(y)) % 5
                for fold in range(5):
                    te = folds == fold; tr = ~te
                    if len(set(y[tr])) < 2:
                        continue
                    mu, sd = F[tr].mean(0), F[tr].std(0); sd[sd == 0] = 1
                    beta = CT8.logistic_fit((F[tr] - mu) / sd, y[tr])
                    Xte = np.column_stack([np.ones(te.sum()), (F[te] - mu) / sd])
                    pred[te] = 1 / (1 + np.exp(-np.clip(Xte @ beta, -30, 30)))
                ok = ~np.isnan(pred)
                return CT8.auc_score(y[ok], pred[ok]), pred
            if len(set(y)) == 2:
                auc_gap, pred_gap = cv_auc(feats[:, :1])
                auc_all, pred_all = cv_auc(feats)
                deltas = []
                for _ in range(2000):
                    idx = rng.integers(0, len(y), len(y))
                    if len(set(y[idx])) < 2:
                        continue
                    deltas.append(CT8.auc_score(y[idx], pred_all[idx])
                                  - CT8.auc_score(y[idx], pred_gap[idx]))
                deltas = np.array(deltas)
                co['hidden_pred'] = {'auc_gap_only': float(auc_gap),
                                     'auc_all': float(auc_all),
                                     'delta_auc': float(auc_all - auc_gap),
                                     'delta_ci': [float(np.percentile(deltas, 2.5)),
                                                  float(np.percentile(deltas, 97.5))]}
            else:
                co['hidden_pred'] = {'defined': False, 'eq_rate': float(y.mean())}
            out[truth][env] = co
    return out


def main():
    quick = '--quick' in sys.argv
    print('CT-8b eps-gate, stvarno, prijedlog nije kanon' + (' [QUICK]' if quick else ''), flush=True)
    if quick:
        for k in (8,):
            for r in [run_rep((k, rep)) for rep in range(2)]:
                print(k, r['rep'], {t: {e: (round(r['cells'][t][e]['gap_best_equiv'], 4),
                                             r['cells'][t][e]['eps']['E0.02']['Q'],
                                             r['cells'][t][e]['eps']['E0.02']['equiv_in'])
                                        for e in CT8.ENVS} for t in CT8.TRUTHS})
        return
    results = {}
    for k in (8, 16):
        cache = f'{HERE}/cache_k{k}.json'
        if os.path.exists(cache):
            reps = json.load(open(cache))
            print(f'k={k} cache {len(reps)}', flush=True)
        else:
            reps = []
            with Pool(int(os.environ.get('POOL_N', '4'))) as p:
                for start in range(0, REPS, 20):
                    chunk = p.map(run_rep, [(k, rep) for rep in range(start, start + 20)])
                    reps.extend(chunk)
                    json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {start + 20}/{REPS}', flush=True)
        rng = np.random.default_rng(CT8.BASE_SEED + 700000 + k)
        results[k] = analyze(k, reps, rng)
        for truth in CT8.TRUTHS:
            for env in CT8.ENVS:
                co = results[k][truth][env]
                print(k, truth, env, 'pool_eq', co['pool_equiv_rate'],
                      'gap_med', co['gap_quantiles']['0.5'],
                      'eq_in@.02/.05/.10/INF',
                      [round(co['eps'][e]['equiv_in_rate'], 3) for e in ('E0.02', 'E0.05', 'E0.1', 'INF')],
                      'RA_EQ@.02/.05/.10/INF',
                      [round(co['eps'][e]['arms']['RA_FULL']['equiv'], 3) for e in ('E0.02', 'E0.05', 'E0.1', 'INF')],
                      'RA_spur@.02/.10',
                      [round(co['eps'][e]['arms']['RA_FULL']['uses_spur'], 3) for e in ('E0.02', 'E0.1')])
    # primary Holm 8 + XOR secondary 8
    def family(truth):
        labels, ps = [], []
        for k in (8, 16):
            for eps in ('E0.05', 'E0.1'):
                labels.append(f'k{k}_{truth}_NEW_RA_EQ_{eps}-E0.02')
                ps.append(results[k][truth]['NEW']['diffs'][f'RA_FULL_{eps}-E0.02_equiv']['p'])
        for k in (8, 16):
            labels.append(f'k{k}_{truth}_NEW_equiv_in_E0.1-E0.02')
            ps.append(results[k][truth]['NEW']['diffs']['equiv_in_E0.1-E0.02']['p'])
        for k in (8, 16):
            labels.append(f'k{k}_{truth}_OLD_RA_spur_E0.1-E0.02')
            ps.append(results[k][truth]['OLD']['diffs']['RA_FULL_E0.1-E0.02_uses_spur']['p'])
        return dict(zip(labels, CT8.holm(ps)))
    holm_and = family('AND2'); holm_xor = family('XOR2')
    verdict = {'holm_primary_and2_8': holm_and, 'holm_secondary_xor2_8': holm_xor, 'E1': {}, 'E2': {}}
    for truth in CT8.TRUTHS:
        for k in (8, 16):
            co = results[k][truth]['NEW']
            d = co['diffs']['RA_FULL_E0.1-E0.02_equiv']
            verdict['E1'][f'{truth}_k{k}'] = bool(
                co['pool_equiv_rate'] >= 0.95
                and co['eps']['E0.02']['equiv_in_rate'] < 0.80
                and d['d'] >= 0.10 and d['ci'][0] > 0
                and (co['eps']['E0.1']['arms']['RA_FULL']['eq_given_in'] or 0) >= 0.80)
            co_old = results[k][truth]['OLD']
            ds = co_old['diffs']['RA_FULL_E0.1-E0.02_uses_spur']
            de = co_old['diffs']['RA_FULL_E0.1-E0.02_equiv']
            verdict['E2'][f'{truth}_k{k}'] = bool(
                (ds['d'] >= 0.10 and ds['ci'][0] > 0) or de['d'] <= -0.05)
    print('=== CT-8b PRESUDA ===')
    print(json.dumps(CT8.sanitize(verdict), indent=1))
    json.dump(CT8.sanitize({'results': {str(k): v for k, v in results.items()},
                            'verdict': verdict}),
              open(f'{HERE}/rezultati_ct8b.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
