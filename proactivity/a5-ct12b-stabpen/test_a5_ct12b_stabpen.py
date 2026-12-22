#!/usr/bin/env python3
"""
CT-12B STAB-PEN zamjenjivost CorrPena.
STVARNO IZVEDENO, PRIJEDLOG, NIJE KANON. Kanon REF v0.9.7.
Svi kriteriji, definicije i parametri zakljucani u ovom docstringu
PRIJE izvedbe i prije ikakvog EQ ishoda ovog testa.
Kontekst AR153-AR156. Cilj: zamjenjivost FUNKCIJE, ne optimizacija.

ZAMRZNUTI REFERENTNI MEHANIZAM: CorrPen score errA+0.10*CP,
lambda=0.10 nepromijenjen, bez podesavanja na CT-12A ishodima.
CP = sredina |corr| varijabli kandidata (CT-11 aparat).

STAB-PEN NEOVISNA DEFINICIJA (zakljucana):
 STAB(c) = sqrt( (1/B) * sum_b (err(c;D_b)-mean_b err(c;D_b))^2 )
 B=32 half-sample podskupa trening podataka, svaki 80 od 160
 primjera BEZ vracanja, rng zakljucan po (k,rep,istina,okolina),
 isti podskupovi za sve kandidate u poolu. err(c;D_b) = udio
 pogresnih predikcija kandidata na D_b (iste oznake ytr).
 Populacijska varijanca (1/B), bez normalizacije po kandidatu.
 STAB ne koristi equiv/ispravnost, CP, okolinu ni EQ.
 INTENZITET lambda_s (zakljucano pravilo, bez EQ): po poolu
 lambda_s = 0.10*median(CP)/median(STAB), tako da medijan kazne
 lambda_s*STAB tocno odgovara medijanu CorrPen kazne 0.10*CP u
 istom poolu. Rang STAB-a unutar poola time se ne mijenja; samo
 se skala prema errA izjednacuje po intenzitetu. lambda_s,
 medijani/sredine/IQR kazni prijavljuju se. Ako median(STAB)=0
 (ne ocekuje se), lambda_s=0 i pool se oznacava degeneriranim.
 NEOVISNOST: Pearson corr(STAB,CP) po poolu, makro sredina;
 ako makro |r|>=0.90, STAB se ne smatra uvjerljivo neovisnom
 alternativom (deskriptivni gate interpretacije, ne EQ presude).
 Spearman takoder deskriptivno.

DIZAJN: 200 rep/k, k8 BEAM128/k16 BEAM512, svjezi seedovi
BASE=2026129000 (ne CT-11/12A/pilot), upareni CRN, istine
AND2/XOR2/ANDOR4/ORAND4, zamrznuti identicni poolovi (generacija
errA+0.008*size bez kazne, CT-11 G1), proxy RA selektor.
Okoline: A=OLD pool (primarno); B=B_SWAP oracle signalna
intervencija na CP dodjelu na istom OLD poolu (STAB nepromijenjen;
sekundarno/deskriptivno); NEW stvarna okolina, zaseban pool
(deskriptivno). Eps makro {0.01,0.02,0.05} jednake tezine.
Uvjeti (score) na OLD poolu: OFF errA; CP_A errA+0.10*CP;
CP_B errA+0.10*CP_SWAP; STAB errA+lambda_s*STAB;
STAB_PERM errA+lambda_s*permutirani STAB medu kandidatima
(zakljucan rng, placebo); STAB_INV errA-lambda_s*STAB
(dijagnostika). Na NEW poolu: OFF, CP (CP_A kljuc), STAB,
STAB_PERM, STAB_INV analogno.

PRIMARNI ESTIMAND bezuvjetno preko svih 200 repova, makro
jednake tezine preko 4 istine x 3 eps, zasebno k, okolina A:
 Delta_STAB-CP = EQ_STAB-EQ_CP; Delta_STAB-OFF = EQ_STAB-EQ_OFF.
 Upareni bootstrap preko repova B=10000, fiksan seed, percentilni
 95% CI.
Ekvivalencija (zamjenjivost) u A po k: 95% CI Delta_STAB-CP
 POTPUNO unutar [-0.05,+0.05] I korist Delta_STAB-OFF donja
 95% CI>0. TOST bootstrap p ekvivalencije =
 max(P(boot Delta<=-0.05), P(boot Delta>=+0.05)) s +1 korekcijom;
 p koristi = P(boot Delta_STAB-OFF<=0) s +1 korekcijom.
HOLM primarna obitelj 4: ekvivalencija A k8, ekvivalencija A k16,
 korist A k8, korist A k16. Presuda zamjenjivosti trazi
 ekvivalenciju+korist po CI kriteriju na OBA k i Holm p<0.05 za
 sva 4 primarna kontrasta. B i NEW sekundarno/deskriptivno s CI,
 bez Holm i bez potvrdjujuce presude.
Klasifikacija: ZAMJENJIVOST_PODRZANA (gornje na oba k);
 STAB_KORISTAN_NE_EKVIVALENTAN (korist na oba k, ekvivalencija
 ne); STAB_NE_KORISTAN (korist pada na >=1 k); mjesovito po k
 inace. Neuspjeh STAB-a NE dokazuje nezamjenjivost CorrPena medu
 svim operatorima, samo da ovaj STAB-PEN u ovom aparatu ne
 zamjenjuje CorrPen.
CP korist u A (Delta_CP-OFF) pozitivna kontrola deskriptivno.

DEKOMPOZICIJA obvezna: dostupnost P(equiv in pool), pristup
P(equiv in quorum) bezuvjetno i |pool s nazivnikom, odabir
P(selected equiv|equiv in quorum) s nazivnikom, EQ, uses_spur,
Q medijan, size, CF; makro i po istini odvojeno (podni efekt),
po okolini/uvjetu/eps u JSON-u. Nedefinirano: pristup|pool bez
pool_equiv repova i odabir bez equiv_in repova = None s
nazivnikom 0, ne imputira se; makro sredina preko definiranih
celija uz ukupne nazivnike.
Signal dijagnostika: corr(STAB,CP), lambda_s, kazne, D_CP i
D_STAB (E[signal|equiv]-E[signal|non-equiv]) deskriptivno.
OGRADE: aparatski rezultat, beam pool, proxy RA, dizajnerove
istine, B_SWAP oracle signalna intervencija, lambda_s medijan-
matching je intenzitetna kalibracija po poolu. Nista nije kanon
bez Danijelova odobrenja.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct12a-pilot')
sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct11-corrpen-isolation')
import test_a5_ct12a_pilot as PILOT
CT11 = PILOT.CT11; CT10 = PILOT.CT10; CT8 = PILOT.CT8

BASE = 2026129000
REPS = 200
TRUTHS = ['AND2', 'XOR2', 'ANDOR4', 'ORAND4']
EPS = [0.01, 0.02, 0.05]
ENVS = ['OLD', 'NEW']
SCORES_OLD = ['OFF', 'CP_A', 'CP_B', 'STAB', 'STAB_PERM', 'STAB_INV']
SCORES_NEW = ['OFF', 'CP_A', 'STAB', 'STAB_PERM', 'STAB_INV']
B_SUB = 32
SUB_N = 80
HERE = os.path.dirname(os.path.abspath(__file__))
BOOT_B = 10000


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def stab_of(k, cand, Xtr, ytr, rng):
    """STAB po zakljucanoj definiciji; vrati stab array."""
    nc_vars = Xtr.shape[1]
    pool = CT8.BitPool(cand, nc_vars)
    pred_w = pool.pred_words(Xtr)
    pred = CT8.pred_bool(pred_w, len(ytr))
    mismatch = (pred != ytr[None, :]).astype(np.float32)
    idx = np.array([rng.choice(len(ytr), size=SUB_N, replace=False)
                    for _ in range(B_SUB)])
    ind = np.zeros((len(ytr), B_SUB), dtype=np.float32)
    for b in range(B_SUB):
        ind[idx[b], b] = 1.0 / SUB_N
    err_b = mismatch @ ind          # [n_cand, B]
    return err_b.std(axis=1)        # populacijski sd (1/B)


def run_env(k, rep, truth, env, draws):
    nc = CT10.TRUTHS[truth][0]
    d, envB, Xtr, ytr, evals, decoy = CT10.dataset(k, truth, env, draws)
    acorr = CT11.acorr_of(d, nc + k)
    cand, gen = CT11.build_candidates(k, d, envB, truth, acorr, 0.0)
    arr = PILOT.cand_arrays(cand)
    errA, cp, equiv = arr['errA'], arr['cp'], arr['equiv'] > 0.5
    ti = TRUTHS.index(truth); ei = ENVS.index(env)
    rng_sub = np.random.default_rng(
        BASE + 300000 + 10000 * k + 100 * rep + 10 * ti + ei)
    stab = stab_of(k, cand, Xtr, ytr, rng_sub)
    med_cp = float(np.median(cp)); med_stab = float(np.median(stab))
    lam_s = 0.10 * med_cp / med_stab if med_stab > 0 else 0.0
    rng_perm = np.random.default_rng(
        BASE + 400000 + 10000 * k + 100 * rep + 10 * ti + ei)
    stab_perm = stab[rng_perm.permutation(len(stab))]
    scores = {'OFF': errA.copy(),
              'CP_A': errA + 0.10 * cp,
              'STAB': errA + lam_s * stab,
              'STAB_PERM': errA + lam_s * stab_perm,
              'STAB_INV': errA - lam_s * stab}
    if env == 'OLD':
        cp_swap = PILOT.cp_from_acorr(arr['vars'],
                                      PILOT.swap_acorr(acorr, nc))
        scores['CP_B'] = errA + 0.10 * cp_swap
    diag, out = CT11.evaluate_pool(k, cand, truth, Xtr, ytr, evals, scores)
    diag['generated'] = bool(gen)
    pen_cp = 0.10 * cp; pen_stab = lam_s * stab
    sig = {
        'corr_stab_cp': float(np.corrcoef(stab, cp)[0, 1])
            if stab.std() > 0 and cp.std() > 0 else None,
        'spearman_stab_cp': spearman(stab, cp),
        'lambda_s': float(lam_s),
        'med_cp': med_cp, 'med_stab': med_stab,
        'pen_cp_median': float(np.median(pen_cp)),
        'pen_stab_median': float(np.median(pen_stab)),
        'pen_cp_mean': float(pen_cp.mean()),
        'pen_stab_mean': float(pen_stab.mean()),
        'pen_cp_iqr': float(np.quantile(pen_cp, .75) - np.quantile(pen_cp, .25)),
        'pen_stab_iqr': float(np.quantile(pen_stab, .75)
                              - np.quantile(pen_stab, .25)),
        'd_cp': float(cp[equiv].mean() - cp[~equiv].mean())
            if equiv.any() and (~equiv).any() else None,
        'd_stab': float(stab[equiv].mean() - stab[~equiv].mean())
            if equiv.any() and (~equiv).any() else None,
        'stab_mean': float(stab.mean()), 'cp_mean': float(cp.mean()),
    }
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


def eq_arr(recs, env, score):
    X = np.zeros((len(recs), len(TRUTHS), len(EPS)))
    for i, r in enumerate(recs):
        for ti, t in enumerate(TRUTHS):
            for ei, eps in enumerate(EPS):
                X[i, ti, ei] = r['cells'][env][t]['conds'][score][f'{eps:g}']['equiv']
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
    """Makro + po istini; eps celije u JSON razini istine."""
    per_truth, macro_rows = {}, []
    for t in TRUTHS:
        rows = []
        for eps in EPS:
            diags = [r['cells'][env][t]['diag'] for r in recs]
            pe = np.array([d['pool_equiv'] for d in diags])
            rr = [r['cells'][env][t]['conds'][score][f'{eps:g}'] for r in recs]
            eqv = np.array([x['equiv'] for x in rr])
            ein = np.array([x['equiv_in'] for x in rr])
            e = {'pool_equiv_rate': float(pe.mean()),
                 'access_uncond': float(ein.mean()),
                 'access_given_pool': float(ein[pe].mean()) if pe.any() else None,
                 'access_n': int(pe.sum()),
                 'select_given_in': float(eqv[ein].mean()) if ein.any() else None,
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
    macro = {key: mm(key) for key in macro_rows[0] if not key.endswith('_n')}
    macro['access_n_total'] = int(sum(e['access_n'] for e in macro_rows))
    macro['select_n_total'] = int(sum(e['select_n'] for e in macro_rows))
    return {'macro': macro, 'per_truth': per_truth}


def analyze_k(recs, k):
    rng = np.random.default_rng(BASE + 700000 + k)
    idx = rng.integers(0, len(recs), size=(BOOT_B, len(recs)))
    out = {'envs': {}}
    for env in ENVS:
        scores = SCORES_OLD if env == 'OLD' else SCORES_NEW
        eq = {s: eq_arr(recs, env, s) for s in scores}
        macro = {s: eq[s].reshape(len(recs), -1).mean(axis=1) for s in scores}
        e = {'eq_macro': {s: float(macro[s].mean()) for s in scores},
             'contrasts': {}, 'per_truth': {}, 'decomp': {}, 'sig': {}}
        pairs = [('STAB_CP', 'STAB', 'CP_A'), ('STAB_OFF', 'STAB', 'OFF'),
                 ('CP_OFF', 'CP_A', 'OFF'), ('STABPERM_OFF', 'STAB_PERM', 'OFF'),
                 ('STABINV_OFF', 'STAB_INV', 'OFF'),
                 ('STAB_STABPERM', 'STAB', 'STAB_PERM')]
        if env == 'OLD':
            pairs += [('STAB_CPB', 'STAB', 'CP_B'), ('CPB_OFF', 'CP_B', 'OFF')]
        for name, a, b in pairs:
            e['contrasts'][name] = clean(boot_stats(macro[a] - macro[b], idx))
        for ti, t in enumerate(TRUTHS):
            pt = {'eq': {s: float(eq[s][:, ti, :].mean()) for s in scores}}
            for name, a, b in pairs:
                per = (eq[a][:, ti, :] - eq[b][:, ti, :]).mean(axis=1)
                pt[name] = clean(boot_stats(per, idx))
            e['per_truth'][t] = pt
        for s in scores:
            e['decomp'][s] = decomp(recs, env, s)
        # signal makro + po istini
        for scope, truths in [('macro', TRUTHS)] + [(t, [t]) for t in TRUTHS]:
            sig = {}
            for key in recs[0]['cells'][env][TRUTHS[0]]['sig']:
                vals = [r['cells'][env][t]['sig'][key]
                        for r in recs for t in truths]
                vals = [v for v in vals if v is not None]
                sig[key] = float(np.mean(vals)) if vals else None
                sig[key + '_median'] = float(np.median(vals)) if vals else None
            e['sig'][scope] = sig
        out['envs'][env] = e
    # primarni p-vrijednosti A
    eq = {s: eq_arr(recs, 'OLD', s) for s in SCORES_OLD}
    macro = {s: eq[s].reshape(len(recs), -1).mean(axis=1) for s in SCORES_OLD}
    d_eq = boot_stats(macro['STAB'] - macro['CP_A'], idx)
    d_ben = boot_stats(macro['STAB'] - macro['OFF'], idx)
    p_equiv = max(float(((d_eq['boot'] <= -0.05).sum() + 1) / (BOOT_B + 1)),
                  float(((d_eq['boot'] >= 0.05).sum() + 1) / (BOOT_B + 1)))
    p_benefit = float(((d_ben['boot'] <= 0).sum() + 1) / (BOOT_B + 1))
    out['p_equiv_A'] = p_equiv
    out['p_benefit_A'] = p_benefit
    ci_eq = out['envs']['OLD']['contrasts']['STAB_CP']['ci']
    ci_ben = out['envs']['OLD']['contrasts']['STAB_OFF']['ci']
    out['equiv_ci_A'] = bool(ci_eq[0] >= -0.05 and ci_eq[1] <= 0.05)
    out['benefit_ci_A'] = bool(ci_ben[0] > 0)
    return out


def main():
    quick = '--quick' in sys.argv
    reps_n = 2 if quick else REPS
    print('CT-12B STAB-PEN, stvarno, prijedlog nije kanon'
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
                    chunk = p.map(run_rep, [(k, r) for r in todo[start:start + step]])
                    reps.extend(chunk)
                    reps.sort(key=lambda r: r['rep'])
                    if not quick:
                        json.dump(CT8.sanitize(reps), open(cache, 'w'))
                    print(f'k={k} {len(reps)}/{reps_n}', flush=True)
        reps = [r for r in reps if r['rep'] < reps_n]
        ana = analyze_k(reps, k)
        results[k] = ana
        a = ana['envs']['OLD']
        print(f"k{k} A EQ OFF={a['eq_macro']['OFF']:.3f} "
              f"CP={a['eq_macro']['CP_A']:.3f} STAB={a['eq_macro']['STAB']:.3f} "
              f"dSTAB-CP={a['contrasts']['STAB_CP']['d']:+.3f} "
              f"CI{a['contrasts']['STAB_CP']['ci']} "
              f"dSTAB-OFF={a['contrasts']['STAB_OFF']['d']:+.3f} "
              f"CI{a['contrasts']['STAB_OFF']['ci']} "
              f"corr={a['sig']['macro']['corr_stab_cp']:.3f} "
              f"lam_s_med={a['sig']['macro']['lambda_s_median']:.3f}",
              flush=True)
        b = ana['envs']['OLD']['contrasts']['STAB_CPB']
        n = ana['envs']['NEW']
        print(f"k{k} B dSTAB-CPB={b['d']:+.3f} CI{b['ci']} | "
              f"NEW EQ OFF={n['eq_macro']['OFF']:.3f} "
              f"CP={n['eq_macro']['CP_A']:.3f} STAB={n['eq_macro']['STAB']:.3f} "
              f"dSTAB-CP={n['contrasts']['STAB_CP']['d']:+.3f} "
              f"CI{n['contrasts']['STAB_CP']['ci']}", flush=True)
    labels = ['equiv_A_k8', 'equiv_A_k16', 'benefit_A_k8', 'benefit_A_k16']
    ps = [results[8]['p_equiv_A'], results[16]['p_equiv_A'],
          results[8]['p_benefit_A'], results[16]['p_benefit_A']]
    holm = dict(zip(labels, CT8.holm(ps)))
    equiv_both = all(results[k]['equiv_ci_A'] for k in (8, 16))
    benefit_both = all(results[k]['benefit_ci_A'] for k in (8, 16))
    holm_all = all(v < 0.05 for v in holm.values())
    if equiv_both and benefit_both and holm_all:
        overall = 'ZAMJENJIVOST_PODRZANA'
    elif benefit_both:
        overall = 'STAB_KORISTAN_NE_EKVIVALENTAN'
    elif not any(results[k]['benefit_ci_A'] for k in (8, 16)):
        overall = 'STAB_NE_KORISTAN'
    else:
        overall = 'MJESOVITO_PO_K'
    print('=== CT-12B PRESUDA ===')
    print(json.dumps({'holm_primary': holm, 'p_raw': dict(zip(labels, ps)),
                      'equiv_ci': {f'k{k}': results[k]['equiv_ci_A']
                                   for k in (8, 16)},
                      'benefit_ci': {f'k{k}': results[k]['benefit_ci_A']
                                     for k in (8, 16)},
                      'overall': overall}, indent=1))
    if not quick:
        json.dump(CT8.sanitize(
            {'base': BASE, 'reps': REPS,
             'results': {str(k): v for k, v in results.items()},
             'holm_primary': holm, 'p_raw': dict(zip(labels, ps)),
             'overall': overall}),
            open(f'{HERE}/rezultati_ct12b.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
