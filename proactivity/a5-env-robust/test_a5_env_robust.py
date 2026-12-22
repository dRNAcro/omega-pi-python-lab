#!/usr/bin/env python3
"""
ENV-ROBUST-PEN test zamjenjivosti CorrPena.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Svi kriteriji, okoline i parametri zakljucani u ovom docstringu
PRIJE izvedbe i prije ikakvog EQ ishoda ovog testa.
Kontekst AR159 (Copilot acceptance A1-A6).

SIGNAL (zakljucan):
 R(c) = sum_e w_e [p_e(c)-pbar(c)]^2, pbar=sum_e w_e p_e(c),
 p_e(c)=err(c;D_e). Score ENV = errA + lambda_R * R(c).
 CorrPen referenca zamrznuta: errA + 0.10*CP.

OKOLINE D_e (definirane unaprijed, neovisno o EQ/equiv ishodima;
signal koristi samo (X_e,y_e) i predikcije kandidata, nikad
equiv/EQ/istinu kandidata):
 4 okoline, w_e=1/4, svaka n_e=40 svjezih primjera (ukupno 160,
 isti broj kao trening skup), svjezi rng po (k,rep,istina,pool-
 okolina). Generiranje kao aparat: xc uniformno, oznaka lab iz
 istine aparata, y_e = lab uz 5% label noise. Mamci kopiraju
 metu uz agree_e: OLD pool meta=lab, NEW pool meta=latentni Z
 neovisan o oznaci (P(Z=1)=py istine). Intervencija okoline je
 agree_e in {0.90, 0.70, 0.50, 0.30} (jacina mamac-meta veze).
 INFORMACIJSKA ASIMETRIJA (ograda unaprijed): ENV koristi 160
 dodatnih oznacenih primjera iz 4 okoline povrh treninga;
 CorrPen koristi samo trening. Prolaz A1-A6 zato znaci
 zamjenjivost UZ dodatne okolinske podatke, ne isti budzet.
 lambda_R (zakljucano pravilo, bez EQ tuninga, bez retuninga):
 po poolu lambda_R = 0.10*median(CP)/median(R), medijan kazne
 izjednacen s CorrPen medijanom u istom poolu. Ako median(R)=0,
 lambda_R=0 i pool oznacen degeneriranim.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026132000, upareni CRN, istine AND2/XOR2/ANDOR4/ORAND4,
zamrznuti identicni poolovi (generacija errA+0.008*size bez
kazne, CT-11 G1), proxy RA selektor, eps makro {0.01,0.02,0.05}
jednake tezine. OLD primarno, NEW sekundarno (osim A5).
Uvjeti: OFF errA; CP errA+0.10*CP; ENV errA+lambda_R*R;
ENV_PERM errA+lambda_R*permutirani R (placebo, zakljucan rng);
ENV_INV errA-lambda_R*R (dijagnostika).
Primarni estimandi makro jednake tezine 4 istine x 3 eps po k,
upareni bootstrap preko repova B=10000 fiksan seed, 95% CI.

ACCEPTANCE A1-A6 (zakljucano; presuda po njima, bez spasavanja):
 A1 nije deterministicka funkcija errA: udio varijance R unutar
    tocnih errA stratuma (SS_within/SS_total po poolu) makro
    >=0.10 na OLD, oba k. (Deterministicka funkcija => 0.)
    Parcijalna korelacija R-CP uz errA deskriptivno.
 A2 razlikuje uz isti errA: OLD makro D_ENV=E[R|equiv]-
    E[R|non-equiv] < 0 I within-errA AUC (parovi equiv/non s
    |errA razlika|<=0.0125, P(R_equiv<R_non)+0.5*izjednacenja)
    >=0.60, oba k.
 A3 nadmasuje placebo: Delta_ENV-ENV_PERM EQ OLD donja 95% CI>0,
    oba k.
 A4 poboljsava EQ i pristup vs OFF: Delta_ENV-OFF EQ OLD donja
    CI>0 I Delta pristupa (equiv_in bezuvjetno, makro) OLD
    donja CI>0, oba k.
 A5 usporediv s CorrPen: 95% CI Delta_ENV-CP POTPUNO unutar
    [-0.05,+0.05] na OLD i NEW, oba k (4 celije). Superiornost
    izvan intervala formalno pada A5 i prijavljuje se odvojeno.
 A6 bez retuninga: proceduralno, lambda_R pravilo i okoline
    zakljucani gore; prolaz po konstrukciji.
HOLM primarna obitelj 10: po k {ENV-OFF EQ OLD, ENV-PERM EQ OLD,
 pristup ENV-OFF OLD, ekvivalencija OLD, ekvivalencija NEW}.
 TOST p ekvivalencije = max(P(boot<=-0.05),P(boot>=0.05)) +1
 korekcija; p koristi = P(boot<=0) +1 korekcija.
Presuda: ZAMJENA_PODRZANA_UZ_OKOLINSKE_PODATKE samo ako A1-A6
 svi prolaze; inace po kriterijima, imenovati koji padaju.
 Neuspjeh ne dokazuje nezamjenjivost CorrPena opcenito.
DEKOMPOZICIJA: dostupnost, pristup bezuvjetno i |pool s
 nazivnikom, odabir|in s nazivnikom, EQ, uses_spur, Q, size,
 CF; makro i po istini, OLD/NEW, JSON po eps celijama.
OGRADE: aparatski rezultat, beam pool, proxy RA, dizajnerove
 istine, okoline su intervencije na mamac vezu u aparatu,
 informacijska asimetrija gore. Nista nije kanon bez
 Danijelova odobrenja.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct12a-pilot')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct11-corrpen-isolation')
import test_a5_ct12a_pilot as PILOT
CT11 = PILOT.CT11; CT10 = PILOT.CT10; CT8 = PILOT.CT8
M = CT10.M

BASE = 2026132000
REPS = 200
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
EPS = [0.01, 0.02, 0.05]
ENVS = ['OLD', 'NEW']
SCORES = ['OFF', 'CP', 'ENV', 'ENV_PERM', 'ENV_INV']
AGREE = [0.90, 0.70, 0.50, 0.30]
W_ENV = [0.25, 0.25, 0.25, 0.25]
N_ENV = 40
HERE = os.path.dirname(os.path.abspath(__file__))
BOOT_B = 10000


def env_datasets(k, rep, truth, env):
    """4 okoline D_e po zakljucanoj definiciji; vrati listu (X,y)."""
    nc, f, py = CT10.TRUTHS[truth]
    ti = TRUTHS.index(truth); ei = ENVS.index(env)
    rng = np.random.default_rng(
        BASE + 500000 + 10000 * k + 100 * rep + 10 * ti + ei)
    out = []
    for agree in AGREE:
        xc = rng.integers(0, 2, size=(N_ENV, nc))
        lab = f(xc)
        z = (rng.random(N_ENV) < py).astype(int)
        tgt = lab if env == 'OLD' else z
        ud = rng.random((N_ENV, k))
        X = CT8.make_X(xc, ud, tgt, agree)
        y = np.where(rng.random(N_ENV) < M.LABEL_NOISE, 1 - lab, lab)
        out.append((X, y))
    return out


def robust_R(cand, nc_vars, datasets):
    pool = CT8.BitPool(cand, nc_vars)
    p = []
    for X, y in datasets:
        pred = CT8.pred_bool(pool.pred_words(X), len(y))
        p.append((pred != y[None, :]).mean(axis=1))
    P = np.array(p).T                      # [n_cand, 4]
    w = np.array(W_ENV)
    pbar = P @ w
    R = ((P - pbar[:, None]) ** 2) @ w
    return R, P


def sig_diag(errA, cp, equiv, R):
    # A1: udio varijance unutar tocnih errA stratuma
    ss_tot = float(((R - R.mean()) ** 2).sum())
    ss_within = 0.0
    for v in np.unique(errA):
        m = errA == v
        if m.sum() > 1:
            ss_within += float(((R[m] - R[m].mean()) ** 2).sum())
    resid_share = ss_within / ss_tot if ss_tot > 0 else None
    # parcijalna korelacija R-CP uz errA (linearna rezidualizacija)
    def resid(a):
        A = np.vstack([np.ones_like(errA), errA]).T
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ coef
    rR, rC = resid(R), resid(cp)
    pcorr = float(np.corrcoef(rR, rC)[0, 1]) \
        if rR.std() > 0 and rC.std() > 0 else None
    corr_R_cp = float(np.corrcoef(R, cp)[0, 1]) \
        if R.std() > 0 and cp.std() > 0 else None
    corr_R_errA = float(np.corrcoef(R, errA)[0, 1]) \
        if R.std() > 0 and errA.std() > 0 else None
    # A2: D_ENV i within-errA AUC
    d_env = float(R[equiv].mean() - R[~equiv].mean()) \
        if equiv.any() and (~equiv).any() else None
    d_cp = float(cp[equiv].mean() - cp[~equiv].mean()) \
        if equiv.any() and (~equiv).any() else None
    auc = None; n_pairs = 0
    if equiv.any() and (~equiv).any():
        e_idx = np.where(equiv)[0]; n_idx = np.where(~equiv)[0]
        de = np.abs(errA[e_idx][:, None] - errA[n_idx][None, :])
        close = de <= 0.0125
        n_pairs = int(close.sum())
        if n_pairs > 0:
            less = (R[e_idx][:, None] < R[n_idx][None, :]) & close
            ties = (R[e_idx][:, None] == R[n_idx][None, :]) & close
            auc = float((less.sum() + 0.5 * ties.sum()) / n_pairs)
    return {'resid_share': resid_share, 'pcorr_R_cp_given_errA': pcorr,
            'corr_R_cp': corr_R_cp, 'corr_R_errA': corr_R_errA,
            'd_env': d_env, 'd_cp': d_cp, 'within_errA_auc': auc,
            'auc_pairs': n_pairs,
            'R_mean': float(R.mean()), 'R_median': float(np.median(R)),
            'R_equiv_mean': float(R[equiv].mean()) if equiv.any() else None,
            'R_nonequiv_mean': float(R[~equiv].mean())
            if (~equiv).any() else None}


def run_env(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    cand, gen = CT11.build_candidates(k, d, envB, truth, acorr, 0.0)
    arr = PILOT.cand_arrays(cand)
    errA, cp, equiv = arr['errA'], arr['cp'], arr['equiv'] > 0.5
    R, P = robust_R(cand, nc + k, env_datasets(k, rep, truth, env))
    med_cp = float(np.median(cp)); med_R = float(np.median(R))
    lam = 0.10 * med_cp / med_R if med_R > 0 else 0.0
    ti = TRUTHS.index(truth); ei = ENVS.index(env)
    rng_perm = np.random.default_rng(
        BASE + 600000 + 10000 * k + 100 * rep + 10 * ti + ei)
    R_perm = R[rng_perm.permutation(len(R))]
    scores = {'OFF': errA.copy(), 'CP': errA + 0.10 * cp,
              'ENV': errA + lam * R, 'ENV_PERM': errA + lam * R_perm,
              'ENV_INV': errA - lam * R}
    diag, out = CT11.evaluate_pool(k, cand, truth, Xtr, ytr, evals, scores)
    diag['generated'] = bool(gen)
    sig = sig_diag(errA, cp, equiv, R)
    pen_cp = 0.10 * cp; pen_env = lam * R
    sig.update({'lambda_R': float(lam), 'med_cp': med_cp, 'med_R': med_R,
                'degenerate': bool(med_R <= 0),
                'pen_cp_median': float(np.median(pen_cp)),
                'pen_env_median': float(np.median(pen_env)),
                'pen_cp_mean': float(pen_cp.mean()),
                'pen_env_mean': float(pen_env.mean()),
                'pen_env_iqr': float(np.quantile(pen_env, .75)
                                     - np.quantile(pen_env, .25)),
                'p_env_mean': [float(P[:, j].mean()) for j in range(4)]})
    return {'diag': diag, 'conds': out, 'sig': sig}


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for env in ENVS:
        rec['cells'][env] = {}
        for truth in TRUTHS:
            nc = CT10.TRUTHS[truth][0]
            rec['cells'][env][truth] = run_env(k, rep, truth, env, draws[nc])
    return rec


def arr_of(recs, env, score, key):
    X = np.zeros((len(recs), len(TRUTHS), len(EPS)))
    for i, r in enumerate(recs):
        for ti, t in enumerate(TRUTHS):
            for ei, eps in enumerate(EPS):
                X[i, ti, ei] = r['cells'][env][t]['conds'][score][
                    f'{eps:g}'][key]
    return X


def boot_stats(per_rep, idx):
    bm = per_rep[idx].mean(axis=1)
    return {'d': float(per_rep.mean()),
            'ci': [float(np.percentile(bm, 2.5)),
                   float(np.percentile(bm, 97.5))],
            'boot': bm}


def clean(s):
    return {kk: vv for kk, vv in s.items() if kk != 'boot'}


def decomp(recs, env, score):
    per_truth, macro_rows = {}, []
    for t in TRUTHS:
        rows = []
        for eps in EPS:
            diags = [r['cells'][env][t]['diag'] for r in recs]
            pe = np.array([d['pool_equiv'] for d in diags])
            rr = [r['cells'][env][t]['conds'][score][f'{eps:g}']
                  for r in recs]
            eqv = np.array([x['equiv'] for x in rr])
            ein = np.array([x['equiv_in'] for x in rr])
            e = {'pool_equiv_rate': float(pe.mean()),
                 'access_uncond': float(ein.mean()),
                 'access_given_pool': float(ein[pe].mean())
                 if pe.any() else None,
                 'access_n': int(pe.sum()),
                 'select_given_in': float(eqv[ein].mean())
                 if ein.any() else None,
                 'select_n': int(ein.sum()),
                 'eq': float(eqv.mean()),
                 'Q_median': float(np.median([x['Q'] for x in rr])),
                 'uses_spur': float(np.mean([x['uses_spur'] for x in rr])),
                 'size': float(np.mean([x['size'] for x in rr])),
                 'cf': float(np.nanmean([x['cf'] for x in rr]))}
            rows.append(e); macro_rows.append(e)
        def m(key, rows=rows):
            vals = [e[key] for e in rows if e[key] is not None]
            return float(np.mean(vals)) if vals else None
        per_truth[t] = {key: m(key) for key in rows[0]
                        if not key.endswith('_n')}
        per_truth[t]['access_n_total'] = int(sum(e['access_n'] for e in rows))
        per_truth[t]['select_n_total'] = int(sum(e['select_n'] for e in rows))
        per_truth[t]['eps_cells'] = {f'{eps:g}': rows[i]
                                     for i, eps in enumerate(EPS)}
    def mm(key):
        vals = [e[key] for e in macro_rows if e[key] is not None]
        return float(np.mean(vals)) if vals else None
    macro = {key: mm(key) for key in macro_rows[0]
             if not key.endswith('_n')}
    macro['access_n_total'] = int(sum(e['access_n'] for e in macro_rows))
    macro['select_n_total'] = int(sum(e['select_n'] for e in macro_rows))
    return {'macro': macro, 'per_truth': per_truth}


def sig_macro(recs, env, idx):
    """Makro signal + bootstrap CI preko repova (sredina istina po repu)."""
    keys = ['resid_share', 'pcorr_R_cp_given_errA', 'corr_R_cp',
            'corr_R_errA', 'd_env', 'd_cp', 'within_errA_auc',
            'lambda_R', 'med_R', 'R_mean', 'R_equiv_mean',
            'R_nonequiv_mean', 'pen_env_median', 'pen_cp_median',
            'pen_env_mean', 'pen_cp_mean']
    out = {}
    for key in keys:
        per_rep = []
        for r in recs:
            vals = [r['cells'][env][t]['sig'][key] for t in TRUTHS]
            vals = [v for v in vals if v is not None]
            per_rep.append(np.mean(vals) if vals else np.nan)
        per_rep = np.array(per_rep, float)
        ok = ~np.isnan(per_rep)
        if ok.sum() == 0:
            out[key] = None; continue
        bm = per_rep[ok][idx[:, :ok.sum()] % ok.sum()].mean(axis=1) \
            if ok.sum() < len(per_rep) else per_rep[idx].mean(axis=1)
        out[key] = {'mean': float(per_rep[ok].mean()),
                    'ci': [float(np.percentile(bm, 2.5)),
                           float(np.percentile(bm, 97.5))],
                    'n_rep': int(ok.sum())}
    out['degenerate_pools'] = int(sum(
        r['cells'][env][t]['sig']['degenerate']
        for r in recs for t in TRUTHS))
    out['auc_pairs_total'] = int(sum(
        r['cells'][env][t]['sig']['auc_pairs']
        for r in recs for t in TRUTHS))
    per_truth = {}
    for t in TRUTHS:
        per_truth[t] = {}
        for key in keys:
            vals = [r['cells'][env][t]['sig'][key] for r in recs]
            vals = [v for v in vals if v is not None]
            per_truth[t][key] = float(np.mean(vals)) if vals else None
    out['per_truth'] = per_truth
    return out


def analyze_k(recs, k):
    rng = np.random.default_rng(BASE + 700000 + k)
    idx = rng.integers(0, len(recs), size=(BOOT_B, len(recs)))
    out = {'envs': {}}
    for env in ENVS:
        eq = {s: arr_of(recs, env, s, 'equiv') for s in SCORES}
        ein = {s: arr_of(recs, env, s, 'equiv_in') for s in SCORES}
        macro = {s: eq[s].reshape(len(recs), -1).mean(axis=1)
                 for s in SCORES}
        macro_in = {s: ein[s].reshape(len(recs), -1).mean(axis=1)
                    for s in SCORES}
        e = {'eq_macro': {s: float(macro[s].mean()) for s in SCORES},
             'contrasts': {}, 'per_truth': {}, 'decomp': {}}
        pairs = [('ENV_CP', 'ENV', 'CP'), ('ENV_OFF', 'ENV', 'OFF'),
                 ('CP_OFF', 'CP', 'OFF'), ('ENV_PERM', 'ENV', 'ENV_PERM'),
                 ('PERM_OFF', 'ENV_PERM', 'OFF'),
                 ('INV_OFF', 'ENV_INV', 'OFF')]
        for name, a, b in pairs:
            e['contrasts'][name] = clean(boot_stats(macro[a] - macro[b], idx))
        e['contrasts']['ACCESS_ENV_OFF'] = clean(
            boot_stats(macro_in['ENV'] - macro_in['OFF'], idx))
        e['contrasts']['ACCESS_ENV_CP'] = clean(
            boot_stats(macro_in['ENV'] - macro_in['CP'], idx))
        for ti, t in enumerate(TRUTHS):
            pt = {'eq': {s: float(eq[s][:, ti, :].mean()) for s in SCORES}}
            for name, a, b in pairs:
                per = (eq[a][:, ti, :] - eq[b][:, ti, :]).mean(axis=1)
                pt[name] = clean(boot_stats(per, idx))
            e['per_truth'][t] = pt
        for s in SCORES:
            e['decomp'][s] = decomp(recs, env, s)
        e['sig'] = sig_macro(recs, env, idx)
        out['envs'][env] = e
    # p-vrijednosti primarne obitelji za ovaj k
    def macro_eq(env, s):
        return arr_of(recs, env, s, 'equiv').reshape(len(recs), -1).mean(axis=1)
    def macro_in(env, s):
        return arr_of(recs, env, s, 'equiv_in').reshape(
            len(recs), -1).mean(axis=1)
    p = {}
    for name, per in [('env_off_old', macro_eq('OLD', 'ENV')
                       - macro_eq('OLD', 'OFF')),
                      ('env_perm_old', macro_eq('OLD', 'ENV')
                       - macro_eq('OLD', 'ENV_PERM')),
                      ('access_old', macro_in('OLD', 'ENV')
                       - macro_in('OLD', 'OFF'))]:
        bm = per[idx].mean(axis=1)
        p[name] = float(((bm <= 0).sum() + 1) / (BOOT_B + 1))
    for env in ENVS:
        per = macro_eq(env, 'ENV') - macro_eq(env, 'CP')
        bm = per[idx].mean(axis=1)
        p[f'equiv_{env.lower()}'] = max(
            float(((bm <= -0.05).sum() + 1) / (BOOT_B + 1)),
            float(((bm >= 0.05).sum() + 1) / (BOOT_B + 1)))
    out['p_primary'] = p
    return out


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    print('ENV-ROBUST-PEN, stvarno, prijedlog nije kanon'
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
                    chunk = p.map(run_rep,
                                  [(k, r) for r in todo[start:start + step]])
                    reps.extend(chunk)
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps = [r for r in reps if r['rep'] < reps_n]
        ana = analyze_k(reps, k)
        results[k] = ana
        for env in ENVS:
            a = ana['envs'][env]
            c = a['contrasts']; s = a['sig']
            print(f"k{k} {env} EQ OFF={a['eq_macro']['OFF']:.3f} "
                  f"CP={a['eq_macro']['CP']:.3f} ENV={a['eq_macro']['ENV']:.3f} "
                  f"PERM={a['eq_macro']['ENV_PERM']:.3f} "
                  f"dENV-CP={c['ENV_CP']['d']:+.3f} CI{c['ENV_CP']['ci']} "
                  f"dENV-OFF={c['ENV_OFF']['d']:+.3f} CI{c['ENV_OFF']['ci']} "
                  f"dENV-PERM={c['ENV_PERM']['d']:+.3f} CI{c['ENV_PERM']['ci']} "
                  f"resid={s['resid_share']['mean']:.3f} "
                  f"D_ENV={s['d_env']['mean']:+.4f} "
                  f"AUC={s['within_errA_auc']['mean']:.3f} "
                  f"lam_med~{s['lambda_R']['mean']:.1f}", flush=True)
    labels, ps = [], []
    for k in (8, 16):
        for name in ('env_off_old', 'env_perm_old', 'access_old',
                     'equiv_old', 'equiv_new'):
            labels.append(f'{name}_k{k}')
            ps.append(results[k]['p_primary'][name])
    holm = dict(zip(labels, CT8.holm(ps)))
    # A1-A6 po zakljucanim kriterijima
    A = {}
    A['A1'] = all(results[k]['envs']['OLD']['sig']['resid_share']['mean']
                  >= 0.10 for k in (8, 16))
    A['A2'] = all(results[k]['envs']['OLD']['sig']['d_env']['mean'] < 0
                  and results[k]['envs']['OLD']['sig']
                  ['within_errA_auc']['mean'] >= 0.60 for k in (8, 16))
    A['A3'] = all(results[k]['envs']['OLD']['contrasts']['ENV_PERM']
                  ['ci'][0] > 0 for k in (8, 16))
    A['A4'] = all(results[k]['envs']['OLD']['contrasts']['ENV_OFF']
                  ['ci'][0] > 0
                  and results[k]['envs']['OLD']['contrasts']
                  ['ACCESS_ENV_OFF']['ci'][0] > 0 for k in (8, 16))
    A['A5'] = all(-0.05 <= results[k]['envs'][env]['contrasts']['ENV_CP']
                  ['ci'][0]
                  and results[k]['envs'][env]['contrasts']['ENV_CP']
                  ['ci'][1] <= 0.05
                  for k in (8, 16) for env in ENVS)
    A['A6'] = True
    overall = ('ZAMJENA_PODRZANA_UZ_OKOLINSKE_PODATKE' if all(A.values())
               else 'ZAMJENA_NIJE_PODRZANA_PO_A1_A6')
    print('=== ENV-ROBUST PRESUDA ===')
    print(json.dumps({'A1_A6': A, 'holm_primary': holm,
                      'p_raw': dict(zip(labels, ps)),
                      'overall': overall}, indent=1))
    if not quick:
        json.dump(CT8.sanitize(
            {'base': BASE, 'reps': REPS, 'agree': AGREE, 'w_env': W_ENV,
             'n_env': N_ENV,
             'results': {str(k): v for k, v in results.items()},
             'holm_primary': holm, 'p_raw': dict(zip(labels, ps)),
             'A1_A6': A, 'overall': overall}),
            open(f'{HERE}/rezultati_env_robust.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
