#!/usr/bin/env python3
"""
CT-12A post-hoc revizija D_quorum. STVARNO IZVEDENO, PRIJEDLOG,
NIJE KANON. Kanon REF v0.9.7.

PITANJE: pilot D_CP mjeri cijeli pool, ne eps kvorum u kojem se
selekcija dogada; D_quorum nije mjeren. Ovdje se mjeri na ISTIM
pilot seedovima (BASE=2026127000, 100 rep/k, k8/k16, istine
AND2/XOR2/ANDOR4/ORAND4) regeneracijom istih poolova (cache pilota
ima samo sazetke), samo signalne konstrukcije A_OLD, B_SWAP,
B_RANKINV, B_PERM na istom poolu. BEZ ikakvog EQ ON/OFF ishoda i
BEZ biranja konstrukcija po ishodu. Aparat se reusea iz pilota
(test_a5_ct12a_pilot) i CT11, bez reimplementacije.

KRITERIJI/DEFINICIJE ZAKLJUCANI PRIJE PUNE IZVEDBE:
- Replikacijsko sidro: D_CP cijelog poola makro (sredina preko
  istina sredina preko definiranih repova, kao pilot) mora
  reproducirati pilot unutar zaokruzivanja (|razlika|<=0.0005):
  A -0.376/-0.402, B_SWAP +0.193/+0.145, B_RANKINV +0.229/+0.190,
  B_PERM +0.008/-0.006 za k8/k16. Ako ne reproducira, skripta staje
  i izvjestava nesklad umjesto D_quorum presude.
- Primarno: D_quorum(eps)=E[CP|equiv u OFF kvorumu]
  -E[CP|non-equiv u OFF kvorumu], OFF kvorum = kandidati s
  errA<=min(errA)+eps, eps u {0.01,0.02,0.05}. Nedefinirano kad u
  kvorumu nema ekvivalenta (ili nema neekvivalenta): ne imputira se,
  prijavljuje se udio definiranih repova po celiji. Makro = sredina
  preko istina sredina preko definiranih repova.
- Sekundarno dijagnosticki: (a) D_rival = CP najboljeg ekvivalenta
  po errA minus CP najboljeg neekvivalenta po errA (cijeli pool,
  tie = redoslijed u poolu; nedefinirano bez ekvivalenta ili bez
  neekvivalenta u poolu); (b) D_ON(eps) = E[CP|equiv]-E[CP|non-equiv]
  unutar ON-score kvoruma score=errA+0.10*CP, score<=min(score)+eps
  (kvorum ovisi o konstrukciji; ista pravila definiranosti).
- Gate prijedlog za Rev B (post-hoc na pilot seedovima, potvrda
  trazi svjeze seedove): B_SWAP inverzija u kvorumu stoji ako makro
  D_quorum A<0<B_SWAP na oba k za sva tri eps, D_quorum definiran u
  sve 4 istine i predznak invertiran (A_istina<0<B_SWAP_istina) u
  >=3/4 istina, za svaki k/eps. Prijavljuje se i omjer doza |D_B/D_A| u kvorumu
  naspram cijelog poola. B_PERM ocekivano ~0 kao kontrola
  (deskriptivno, bez dodatnog praga).
- Bootstrap preko repova: indeksi repova resampliraju se unutar k
  (isti indeksi za sve istine i konstrukcije, upareno A vs B na
  istom poolu), B=10000, seed fiksan; percentilni 95% CI za makro
  D_quorum po k/eps/konstrukciji i za uparenu razliku B-A.
  Gate je kriterij predznaka na tockastim procjenama, ne obitelj
  p-testova, pa se Holm ne primjenjuje; CI su deskriptivni/post-hoc.
- Ograde: isti pilot seedovi (nije svjeza replikacija), B_SWAP
  oracle signalna intervencija, inverzija ugradena konstrukcijom
  nije nalaz, pitanje je samo vidi li je mehanizam unutar kvoruma;
  aparatski rezultat, beam pool, proxy RA, dizajnerove istine.
"""
import json, os, sys, warnings
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, '/home/hatch/workspace/proactivity/a5-ct12a-pilot')
import test_a5_ct12a_pilot as PILOT
CT11 = PILOT.CT11; CT10 = PILOT.CT10

BASE = PILOT.BASE
REPS = int(os.environ.get('REPS', '100'))
TRUTHS = PILOT.TRUTHS
KS = (8, 16)
CONSTR = ['A_OLD', 'B_SWAP', 'B_RANKINV', 'B_PERM']
EPS = (0.01, 0.02, 0.05)
HERE = os.path.dirname(os.path.abspath(__file__))
ANCHOR = {  # pilot makro D_CP cijelog poola, k8/k16
    'A_OLD': (-0.376, -0.402), 'B_SWAP': (0.193, 0.145),
    'B_RANKINV': (0.229, 0.190), 'B_PERM': (0.008, -0.006)}
BOOT_B = 10000
BOOT_SEED = 20261217


def d_in_mask(cp, eq, mask):
    m_eq, m_ne = mask & eq, mask & ~eq
    if m_eq.any() and m_ne.any():
        return float(cp[m_eq].mean() - cp[m_ne].mean())
    return None


def metrics(arr, cp):
    errA, eq = arr['errA'], arr['equiv'] > 0.5
    out = {'d_cp_pool': d_in_mask(cp, eq, np.ones(len(cp), bool)),
           'd_quorum': {}, 'd_on': {}}
    # D_rival: najbolji po errA, tie = redoslijed u poolu
    order = np.argsort(errA, kind='mergesort')
    best_eq = next((i for i in order if eq[i]), None)
    best_ne = next((i for i in order if not eq[i]), None)
    out['d_rival'] = (float(cp[best_eq] - cp[best_ne])
                      if best_eq is not None and best_ne is not None else None)
    score = errA + 0.10 * cp
    for eps in EPS:
        out['d_quorum'][str(eps)] = d_in_mask(cp, eq, errA <= errA.min() + eps)
        out['d_on'][str(eps)] = d_in_mask(cp, eq, score <= score.min() + eps)
    return out


def run_rep(args):
    k, rep = args
    draws = {nc: CT10.base_draws(k, rep, nc, BASE) for nc in (2, 4)}
    rec = {'k': k, 'rep': rep, 'cells': {}}
    for ti, truth in enumerate(TRUTHS):
        nc = CT10.TRUTHS[truth][0]
        dr = draws[nc]
        d, envB, *_ = CT10.dataset(k, truth, 'OLD', dr)
        acorr = CT11.acorr_of(d, nc + k)
        cand, _gen = CT11.build_candidates(k, d, envB, truth, acorr, 0.0)
        arr = PILOT.cand_arrays(cand)
        rng = np.random.default_rng(BASE + 500000 + 10000 * k + 100 * rep + ti)
        perm = rng.permutation(len(acorr))
        variants = {'A_OLD': None,
                    'B_SWAP': PILOT.swap_acorr(acorr, nc),
                    'B_RANKINV': PILOT.rankinv_acorr(acorr),
                    'B_PERM': [acorr[i] for i in perm]}
        cell = {'pool_size': int(len(arr['errA'])),
                'equiv_in_pool': int((arr['equiv'] > 0.5).sum()),
                'quorum': {}, 'constr': {}}
        errA, eq = arr['errA'], arr['equiv'] > 0.5
        for eps in EPS:
            m = errA <= errA.min() + eps
            cell['quorum'][str(eps)] = {
                'q_size': int(m.sum()), 'n_eq': int((m & eq).sum()),
                'n_ne': int((m & ~eq).sum())}
        for name, ac in variants.items():
            cp = arr['cp'] if ac is None else PILOT.cp_from_acorr(arr['vars'], ac)
            cell['constr'][name] = metrics(arr, cp)
        rec['cells'][truth] = cell
    return rec


def arr_of(recs, k, key, eps=None):
    """(truth, rep, constr) s NaN za nedefinirano."""
    X = np.full((len(TRUTHS), REPS, len(CONSTR)), np.nan)
    for r in recs:
        if r['k'] != k:
            continue
        for ti, truth in enumerate(TRUTHS):
            for ci, name in enumerate(CONSTR):
                m = r['cells'][truth]['constr'][name]
                v = m[key] if eps is None else m[key][str(eps)]
                if v is not None:
                    X[ti, r['rep'], ci] = v
    return X


def macro_of(X):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.nanmean(X, axis=1), axis=0)  # (constr,)


def boot_macro(X, idx):
    """idx (B, reps) -> (B, constr) makro vrijednosti."""
    out = np.empty((idx.shape[0], X.shape[2]))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for s in range(0, idx.shape[0], 500):
            chunk = idx[s:s + 500]
            samp = X[:, chunk, :]              # truth,B,rep,constr
            out[s:s + 500] = np.nanmean(np.nanmean(samp, axis=2), axis=0)
    return out


def ci(v):
    if np.all(np.isnan(v)):
        return [float('nan'), float('nan')]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def cell_stats(recs, k, truth, name, key, eps=None):
    vals, defined = [], 0
    for r in recs:
        if r['k'] != k:
            continue
        m = r['cells'][truth]['constr'][name]
        v = m[key] if eps is None else m[key][str(eps)]
        if v is not None:
            vals.append(v); defined += 1
    return {'mean': float(np.mean(vals)) if vals else None,
            'defined_frac': defined / REPS, 'n_defined': defined}


def main():
    cache = os.path.join(HERE, f'cache_reps{REPS}.json')
    if os.path.exists(cache):
        recs = json.load(open(cache))
    else:
        tasks = [(k, rep) for k in KS for rep in range(REPS)]
        with Pool(4) as pool:
            recs = pool.map(run_rep, tasks)
        json.dump(recs, open(cache, 'w'))

    rng = np.random.default_rng(BOOT_SEED)
    idx = {k: rng.integers(0, REPS, size=(BOOT_B, REPS)) for k in KS}

    # --- replikacijsko sidro prije ikakve D_quorum presude ---
    anchor, anchor_ok = {}, True
    for ki, k in enumerate(KS):
        mac = macro_of(arr_of(recs, k, 'd_cp_pool'))
        for ci_, name in enumerate(CONSTR):
            exp, got = ANCHOR[name][ki], float(mac[ci_])
            ok = abs(got - exp) <= 0.0005
            anchor_ok &= ok
            anchor[f'{name}_k{k}'] = {'expected': exp, 'got': got,
                                      'diff': got - exp, 'ok': bool(ok)}
    lines = ['CT-12A D_quorum post-hoc revizija (prijedlog, nije kanon; '
             'kanon REF v0.9.7)',
             f'BASE={BASE} REPS={REPS}/k k={KS} istine={TRUTHS} '
             f'bootstrap B={BOOT_B} seed={BOOT_SEED}', '',
             'REPLIKACIJSKO SIDRO D_CP cijelog poola makro:']
    for key, a in anchor.items():
        lines.append(f"  {key}: pilot={a['expected']:+.3f} "
                     f"regenerirano={a['got']:+.4f} razlika={a['diff']:+.4f} "
                     f"{'OK' if a['ok'] else 'NESKLAD'}")
    if not anchor_ok:
        lines.append('SIDRO NE REPRODUCIRA: stajem, nema D_quorum presude.')
        txt = '\n'.join(lines) + '\n'
        open(os.path.join(HERE, 'rezultati_ct12a_dquorum.txt'), 'w').write(txt)
        json.dump({'anchor': anchor, 'anchor_ok': False},
                  open(os.path.join(HERE, 'rezultati_ct12a_dquorum.json'), 'w'),
                  indent=1)
        print(txt)
        raise SystemExit(1)
    lines.append('Sidro reproducira unutar zaokruzivanja na svim '
                 'konstrukcijama/k.')

    out = {'base': BASE, 'reps': REPS, 'anchor': anchor, 'anchor_ok': True,
           'macro': {}, 'cells': {}, 'gate': {}, 'records': recs}

    # --- makro + CI za sve metrike ---
    metric_specs = [('d_cp_pool', None), ('d_rival', None)] + \
                   [('d_quorum', e) for e in EPS] + [('d_on', e) for e in EPS]
    boot_store = {}
    for k in KS:
        for key, eps in metric_specs:
            X = arr_of(recs, k, key, eps)
            mac, boot = macro_of(X), boot_macro(X, idx[k])
            boot_store[(k, key, eps)] = boot
            label = f'{key}' + (f'_eps{eps}' if eps else '') + f'_k{k}'
            out['macro'][label] = {
                name: {'macro': float(mac[ci_]), 'ci95': ci(boot[:, ci_]),
                       'paired_diff_vs_A_ci95':
                           ci(boot[:, ci_] - boot[:, 0]) if ci_ else None,
                       'paired_diff_vs_A': float(mac[ci_] - mac[0]) if ci_ else None}
                for ci_, name in enumerate(CONSTR)}
            lines.append(f"\n{label}: " + '  '.join(
                f"{name}={mac[ci_]:+.3f} CI[{ci(boot[:, ci_])[0]:+.3f},"
                f"{ci(boot[:, ci_])[1]:+.3f}]"
                for ci_, name in enumerate(CONSTR)))

    # --- celije: definiranost i kvorum velicine ---
    for k in KS:
        for truth in TRUTHS:
            cells_k = [r['cells'][truth] for r in recs if r['k'] == k]
            entry = {'pool_size_mean': float(np.mean(
                        [c['pool_size'] for c in cells_k])),
                     'quorum': {}, 'd_quorum': {}, 'd_cp_pool': {},
                     'd_rival': {}, 'd_on': {}}
            for eps in EPS:
                entry['quorum'][str(eps)] = {
                    f'{f}_mean': float(np.mean([c['quorum'][str(eps)][f]
                                                for c in cells_k]))
                    for f in ('q_size', 'n_eq', 'n_ne')}
                for name in CONSTR:
                    entry['d_quorum'].setdefault(str(eps), {})[name] = \
                        cell_stats(recs, k, truth, name, 'd_quorum', eps)
                    entry['d_on'].setdefault(str(eps), {})[name] = \
                        cell_stats(recs, k, truth, name, 'd_on', eps)
            for name in CONSTR:
                entry['d_cp_pool'][name] = cell_stats(
                    recs, k, truth, name, 'd_cp_pool')
                entry['d_rival'][name] = cell_stats(
                    recs, k, truth, name, 'd_rival')
            out['cells'][f'k{k}_{truth}'] = entry

    # --- gate prijedlog + doze ---
    gate_all = True
    for k in KS:
        pool_mac = macro_of(arr_of(recs, k, 'd_cp_pool'))
        for eps in EPS:
            X = arr_of(recs, k, 'd_quorum', eps)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                per_truth = np.nanmean(X, axis=1)  # truth x constr
            mac = macro_of(X)
            defined_truths = [ti for ti in range(len(TRUTHS))
                              if not np.isnan(per_truth[ti, 0])
                              and not np.isnan(per_truth[ti, 1])]
            n_inv = sum(1 for ti in defined_truths
                        if per_truth[ti, 0] < 0 < per_truth[ti, 1])
            need = int(np.ceil(0.75 * len(defined_truths))) if defined_truths else 99
            ok = bool(mac[0] < 0 < mac[1] and n_inv >= need
                      and len(defined_truths) == len(TRUTHS))
            gate_all &= ok
            doses = {name: {'quorum': float(abs(mac[ci_] / mac[0])),
                            'pool': float(abs(pool_mac[ci_] / pool_mac[0]))}
                     for ci_, name in enumerate(CONSTR) if ci_}
            out['gate'][f'k{k}_eps{eps}'] = {
                'macro_A': float(mac[0]), 'macro_B_SWAP': float(mac[1]),
                'n_truths_inverted': n_inv,
                'n_truths_defined': len(defined_truths),
                'need': need, 'pass': ok, 'dose_ratios': doses,
                'per_truth': {TRUTHS[ti]: {name: (None if np.isnan(
                    per_truth[ti, ci_]) else float(per_truth[ti, ci_]))
                    for ci_, name in enumerate(CONSTR)}
                    for ti in range(len(TRUTHS))}}
            lines.append(
                f"GATE k{k} eps={eps}: A={mac[0]:+.3f} B_SWAP={mac[1]:+.3f} "
                f"invertirano {n_inv}/{len(defined_truths)} istina "
                f"(treba >={need}) -> {'PROLAZ' if ok else 'PAD'}; "
                f"doza |B_SWAP/A| kvorum={doses['B_SWAP']['quorum']:.3f} "
                f"pool={doses['B_SWAP']['pool']:.3f}")
    out['gate']['overall_pass'] = bool(gate_all)
    lines.append(f"\nGATE PRIJEDLOG UKUPNO: "
                 f"{'PROLAZ' if gate_all else 'PAD'} "
                 f"(post-hoc, pilot seedovi; potvrda trazi svjeze seedove)")

    json.dump(out, open(os.path.join(HERE, 'rezultati_ct12a_dquorum.json'), 'w'),
              indent=1)
    txt = '\n'.join(lines) + '\n'
    open(os.path.join(HERE, 'rezultati_ct12a_dquorum.txt'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
